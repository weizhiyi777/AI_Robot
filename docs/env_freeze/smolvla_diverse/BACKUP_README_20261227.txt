# Backup smolvla_diverse_base_20261227

Remote directory: `/Private_Cloud/AI_Robot/`
Created: 2026-12-27 09:41:36
Verify all parts with `sha256sum -c smolvla_diverse_base_20261227_SHA256SUMS.txt`.
Upload/verification log: `smolvla_diverse_base_20261227_backup.log`.

## New on 2026-12-27

| component | remote pattern | parts | size |
|---|---|---:|---:|
| checkpoints | `smolvla_diverse_base_20261227_checkpoints.tar.part-000..016` | 17 | 17239152640 bytes |
| env | `smolvla_diverse_base_20261227_env.tar.gz.part-000..004` | 5 | 4658553794 bytes |
| snapshot | `smolvla_diverse_base_20261227_snapshot.tar.gz` | 1 | 29476773 bytes |

- `checkpoints`: tar of `/hy-tmp/smol_atomic_diverse_ft1_base/` (all 9 checkpoints
  002000, 004000, ..., 018000, including `pretrained_model` and `training_state`),
  `/hy-tmp/eval_diverse_base/`, and `/hy-tmp/logs/`.
  Restore (explicit ordered parts):
  ```bash
  cat \
  smolvla_diverse_base_20261227_checkpoints.tar.part-000 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-001 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-002 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-003 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-004 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-005 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-006 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-007 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-008 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-009 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-010 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-011 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-012 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-013 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-014 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-015 \
  smolvla_diverse_base_20261227_checkpoints.tar.part-016 \
  | tar xf - -C /hy-tmp
  ```
- `env`: tar.gz of `/root/Code/AI_Robot/{.venv-smol,.venv-libero,third_party,assets}` plus
  `env_aux/` containing `env_extras/`, `openvla-oft/`, `libero-config.yaml`,
  `pip_freeze_smol.txt`, `pip_freeze_libero.txt`, `versions.txt`.
  Restore to the repo root (exact same paths are required because venv symlinks/shebangs are absolute):
  ```bash
  cat \
  smolvla_diverse_base_20261227_env.tar.gz.part-000 \
  smolvla_diverse_base_20261227_env.tar.gz.part-001 \
  smolvla_diverse_base_20261227_env.tar.gz.part-002 \
  smolvla_diverse_base_20261227_env.tar.gz.part-003 \
  smolvla_diverse_base_20261227_env.tar.gz.part-004 \
  | tar xzf - -C /root/Code/AI_Robot
  cp -a /root/Code/AI_Robot/env_aux/env_extras /hy-tmp/env_extras
  cp -a /root/Code/AI_Robot/env_aux/openvla-oft /hy-tmp/openvla-oft
  mkdir -p ~/.libero && cp /root/Code/AI_Robot/env_aux/libero-config.yaml ~/.libero/config.yaml
  rm -rf /root/Code/AI_Robot/env_aux   # optional: only restore staging copies
  ```
- `snapshot`: current `AI_Robot` working tree (`repo_current.tar`), git bundle
  (`AI_Robot_current_smolvla_diverse_base_20261227.bundle`), `git_diff.patch`, `git_status.txt`.
  Inspect/restore:
  ```bash
  mkdir -p /hy-tmp/restore_snapshot_smolvla_diverse_base_20261227
  tar xzf smolvla_diverse_base_20261227_snapshot.tar.gz -C /hy-tmp/restore_snapshot_smolvla_diverse_base_20261227
  # or clone current git history from the bundle:
  git clone /hy-tmp/restore_snapshot_smolvla_diverse_base_20261227/AI_Robot_current_smolvla_diverse_base_20261227.bundle AI_Robot
  ```

## Already backed up on 2026-12-26 (re-verified present 2026-12-27)

| component | remote pattern | parts | bytes |
|---|---|---:|---:|
| dataset | `smolvla_diverse_base_20261226_dataset.tar.part-000..011` | 12 | 12,666,675,200 |
| models | `smolvla_diverse_base_20261226_models.tar.part-000..001` | 2 | 1,222,973,440 |
| snapshot_20261226 | `smolvla_diverse_base_20261226_snapshot.tar.part-000` | 1 | 550,236,160 |

- dataset: `/hy-tmp/data/HuggingFaceVLA/smol-libero-atomic-diverse`
  Restore:
  ```bash
  cat \
  smolvla_diverse_base_20261226_dataset.tar.part-000 \
  smolvla_diverse_base_20261226_dataset.tar.part-001 \
  smolvla_diverse_base_20261226_dataset.tar.part-002 \
  smolvla_diverse_base_20261226_dataset.tar.part-003 \
  smolvla_diverse_base_20261226_dataset.tar.part-004 \
  smolvla_diverse_base_20261226_dataset.tar.part-005 \
  smolvla_diverse_base_20261226_dataset.tar.part-006 \
  smolvla_diverse_base_20261226_dataset.tar.part-007 \
  smolvla_diverse_base_20261226_dataset.tar.part-008 \
  smolvla_diverse_base_20261226_dataset.tar.part-009 \
  smolvla_diverse_base_20261226_dataset.tar.part-010 \
  smolvla_diverse_base_20261226_dataset.tar.part-011 \
  | tar xf - -C /hy-tmp/data/HuggingFaceVLA
  ```
- models: `/hy-tmp/models` (`smolvla_libero` + `smolvlm2-500m-instruct`)
  Restore:
  ```bash
  cat \
  smolvla_diverse_base_20261226_models.tar.part-000 \
  smolvla_diverse_base_20261226_models.tar.part-001 \
  | tar xf - -C /hy-tmp
  ```
- snapshot_20261226: prior code snapshot, LIBERO source, env_extras, old logs, model configs.

## Important note about older archives

The following archives recorded in docs earlier were **not present** in the remote
`/Private_Cloud/AI_Robot/` listing on 2026-12-27:
`smolvla_diverse_20261226.tar` (old ck5000/10000/15000 + dataset),
`smolvla_old_atomic_balanced_20261226.tar`,
`AI_Robot_venv_libero_20261222.tar.gz`,
`oft-object.tar`, `oft-spatial.tar`.
The old ck10000 weights are therefore not part of the current remote backup.
This 2026-12-27 backup covers the current base-init run (`smol_atomic_diverse_ft1_base`)
and a fresh full environment snapshot.

