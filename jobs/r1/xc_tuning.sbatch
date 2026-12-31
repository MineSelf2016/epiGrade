#!/bin/bash
#SBATCH --job-name=epi_xctune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=logs/r1_xctune_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VARIANT="${1:?usage: xc_tuning.sbatch <variant> <transfer>}"
TRANSFER="${2:?usage: xc_tuning.sbatch <variant> <transfer>}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then echo "submit without --array"; exit 2; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
PROTO=code/configs/r1_xc_tuning_frozen.json
LINE=$(.venv/bin/python - "$PROTO" "$VARIANT" "$TRANSFER" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
v, t = sys.argv[2], sys.argv[3]
if v not in p["variants"] or t not in p["transfers"]:
    sys.exit(f"unknown variant/transfer {v}/{t}")
tr = p["transfers"][t]
seeds = p["variants"][v]["train_seeds"]
assert seeds and all(isinstance(s, int) for s in seeds) and len(set(seeds)) == len(seeds)
print(tr["atlas"], tr["atlas_name"], tr["query"], tr["query_name"], tr["atlas_subsample"],
      tr["n_proteins"], ",".join(map(str, seeds)))
PY
)
read -r ATLAS ANAME QUERY QNAME SUB NPROT SEEDS <<< "$LINE"
[[ -n "$SEEDS" ]] || { echo "protocol lookup failed"; exit 2; }
CONFIG_SRC="code/configs/r1_xc_tuning/${VARIANT}.yaml"
[[ -f "$CONFIG_SRC" ]] || { echo "missing $CONFIG_SRC"; exit 2; }
SNAPDIR="results_fused/r1/xc_tuning/_snapshots/${VARIANT}_${TRANSFER}_job${SLURM_JOB_ID}"
mkdir -p "results_fused/r1/xc_tuning/_snapshots"
mkdir "$SNAPDIR"
CONFIG="$SNAPDIR/config.yaml"
cp "$CONFIG_SRC" "$CONFIG"; cp "$PROTO" "$SNAPDIR/protocol.json"
chmod a-w "$CONFIG" "$SNAPDIR/protocol.json"
.venv/bin/python - "$SNAPDIR/protocol.json" "$VARIANT" "$CONFIG" code/configs/fused.yaml <<'PY'
import copy, json, sys, yaml
proto, variant, snap, base = sys.argv[1:5]
expected = copy.deepcopy(yaml.safe_load(open(base)))
for key, value in json.load(open(proto))["variants"][variant]["overrides"].items():
    section, name = key.split(".")
    expected[section][name] = value
got = yaml.safe_load(open(snap))
if got != expected:
    sys.exit(f"snapshot {snap} != fused.yaml + overrides of {variant}")
print("config snapshot verified")
PY
MANIFEST=code/configs/r1_xc_tuning_manifest.json
verify_manifest() { .venv/bin/python - "$MANIFEST" <<'PY'
import hashlib, json, sys
m = json.load(open(sys.argv[1]))
bad = [f for f, h in m["files"].items()
       if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
if bad:
    sys.exit(f"manifest mismatch: {bad}")
PY
}
verify_manifest
MANIFEST_SHA=$(sha256sum "$MANIFEST" | cut -c1-64)
CODE0="$MANIFEST_SHA"
echo "host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD) start=$(date)"
echo "variant=$VARIANT transfer=$TRANSFER seeds=$SEEDS config_sha256=$(sha256sum "$CONFIG" | cut -c1-64) protocol_sha256=$(sha256sum "$PROTO" | cut -c1-64)"
echo "manifest_sha256=$MANIFEST_SHA"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
mkdir -p "results_fused/r1/xc_tuning/${VARIANT}"
IFS=',' read -ra SEEDLIST <<< "$SEEDS"
for S in "${SEEDLIST[@]}"; do
  OUT="results_fused/r1/xc_tuning/${VARIANT}/${TRANSFER}_s${S}"
  echo "=== seed $S -> $OUT $(date)"
  .venv/bin/python -u code/experiments/run_cross_cohort_epigrade.py \
    --atlas "data/processed/${ATLAS}.h5ad" --atlas-name "$ANAME" \
    --query "data/processed/${QUERY}.h5ad" --query-name "$QNAME" \
    --output "$OUT" --atlas-subsample "$SUB" --device cuda --skip-baselines \
    --config "$CONFIG" --train-seed "$S" --defer-complete
  verify_manifest || { echo "code/config changed during the job"; exit 3; }
  cp "$CONFIG" "$OUT/config_used.yaml"
  printf '%s\n' "$MANIFEST_SHA" > "$OUT/manifest_sha256.txt"
  .venv/bin/python - "$OUT" "$NPROT" "$S" "$CONFIG" "$SNAPDIR/protocol.json" "$VARIANT" "$TRANSFER" <<'PY'
import json, math, sys
out, nprot, seed, config, proto, variant, transfer = sys.argv[1:8]
nprot, seed = int(nprot), int(seed)
assert open(f"{out}/COMPUTED").read().strip() == "ok"
h = json.load(open(f"{out}/harmonisation.json"))
s = json.load(open(f"{out}/summary.json"))
assert h["n_shared_proteins"] == nprot, (h["n_shared_proteins"], nprot)
assert h["data_seed"] == 42 and h["train_seed"] == seed, (h["data_seed"], h["train_seed"])
assert h["validation_split"] == "donor-held-out", h["validation_split"]
assert h["config"] == config, h["config"]
assert {"EpiGrade", "ensemble", "retrieval_prior"} <= set(s["methods"]), set(s["methods"])
for name, m in s["methods"].items():
    assert math.isfinite(m["pcc_protein_mean"]) and math.isfinite(m["pcc_cell_mean"]), name
assert not s.get("failed_methods"), s["failed_methods"]
pcc = s["methods"]["EpiGrade"]["pcc_protein_mean"]
print(f"check ok: {out} EpiGrade PCC-P={pcc:.5f} "
      f"ensemble={s['methods']['ensemble']['pcc_protein_mean']:.5f}")
if variant == "v0_published" and seed == 42:
    pub_dir = json.load(open(proto))["transfers"][transfer]["published_run"]
    pub = json.load(open(f"{pub_dir}/summary.json"))
    pub_h = json.load(open(f"{pub_dir}/harmonisation.json"))
    assert pub_h["shared_proteins"] == h["shared_proteins"], "protein order differs from published run"
    ref = pub["methods"]["EpiGrade"]["pcc_protein_mean"]
    print(f"reproduction control: published {ref:.5f}, this run {pcc:.5f}, diff {pcc - ref:+.5f}")
    if not abs(pcc - ref) <= 0.002:
        sys.exit("reproduction control FAILED (|diff| > 0.002)")
open(f"{out}/COMPLETE", "w").write("ok\n")
PY
done
echo "end=$(date)"
