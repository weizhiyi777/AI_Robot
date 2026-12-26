AI_Robot backup, 2026-12-26 (local commit da69130)

Archive 1: smolvla_diverse_20261226.tar
  data/HuggingFaceVLA/smol-libero-atomic-diverse/   (new 21-task diverse atomic dataset, 12G)
  smol_atomic_diverse_ft1/                          (checkpoints 005000/010000/015000, best ck10000 26/40 = 65%)
  eval_diverse_* / diag_ep2_ep7 / logs/             (eval JSONs, diagnostics, training/eval logs)
  AI_Robot_da69130.bundle                           (git bundle including all commits up to da69130)
  BACKUP_README_20261226.txt

Archive 2: smolvla_old_atomic_balanced_20261226.tar
  data/HuggingFaceVLA/smol-libero-atomic/           (old atomic pilot dataset)
  data/HuggingFaceVLA/smol-libero-atomic-balanced/  (balanced replay dataset)
  smol_min_ft5/ smol_multi_ft2/ smol_atomic_ft1/ smol_atomic_balanced_ft1/
  eval_atomic_* eval_balanced_* eval_base_retest eval_decomposed_* eval_multi_* / logs/
  BACKUP_README_20261226.txt

Already backed up remotely before this run:
  /Private_Cloud/AI_Robot/libero_datasets_20261224.tar  (HuggingFaceVLA/libero + smol-libero)

Restore examples:
  tar xf smolvla_diverse_20261226.tar -C /hy-tmp
  git clone /path/to/AI_Robot_da69130.bundle AI_Robot
