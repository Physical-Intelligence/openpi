# Train and serve hierarchical π0.5

The `pi05_xlerobot_subtasks` configuration starts from the official π0.5 base weights. It implements the two conditional predictions in Figure 3 and Section IV of the [π0.5 paper](https://arxiv.org/html/2504.16054v1#S4). The camera encoder and language backbone are shared. The planner generates the next subtask from the current images and the overall instruction. The flow expert sees image features, subtask text and normalized proprioception. It receives a fresh context without the overall instruction.

## Prepare supervision

Use existing LeRobot v2.1 observations, measured states, action chunks and normalization statistics. Add `meta/subtasks.jsonl` to the dataset. Include one record per contiguous interval, ordered within each episode. The first frame is inclusive and the end frame is exclusive.

```json
{"episode_index":0,"start_frame":0,"end_frame":120,"instruction":"Stack all the blocks on the table into one tower.","subtask":"Pick up the purple block with the right gripper."}
```

Cover each frame exactly once. The optional `instruction` must be consistent throughout an episode. Omit it to use the dataset task. The loader excludes actions after a subtask or episode boundary from flow attention and supervision. For FAST targets it holds the last valid action through the end of the chunk.

For ordinary XLeRobot tabletop recordings converted with the provenance-preserving exporter, run the labeler on the dataset directory. It matches recorded phase, arm and block identity with the scene generator’s color palette. It writes a metadata sidecar and refuses to replace different annotations. Use `--output` to preview a revision. The recovery labeler uses the recorded arm and block for each attempt, including a hand switch or a second placement at the same level after a collapse. Frames marked `"train":false` are excluded from both objectives. Neighboring chunks stop at the boundary. A physically blocked episode can teach the robot to leave an unreachable block. Human or offline video annotations can use the same interval format. Review frames against the annotation boundaries before training.

```bash
# Export accepted raw collections together, including their interval labels.
python scripts/convert_xlerobot_stacks.py "$ORDINARY_COLLECTION" "$RECOVERY_COLLECTION"
# For an already converted dataset, add or verify the sidecar independently.
python scripts/label_stack_subtasks.py "$HF_LEROBOT_HOME/local/xlerobot_tabletop_stack"
python scripts/compute_norm_stats.py --config-name pi05_xlerobot_subtasks
python scripts/train.py pi05_xlerobot_subtasks --exp-name xlerobot-subtasks
```

The preset reads base parameters from `weights/pi05_base/params`. On GB10 run Python commands with the project's `./run-policy-python` launcher and set `HF_LEROBOT_HOME` to the exported dataset collection root. PyTorch training uses the repository's usual patched Transformers installation and PyTorch checkpoint conversion.

For a live raw collection, running the labeler on its directory writes `subtasks.jsonl` beside each trajectory. Add `--follow-until 500` to include new accepted episodes. Existing videos and robot trajectories are read-only. The converter re-indexes the sidecars when combining collections.

## Objectives and inference

The preset combines causal next-token cross-entropy on subtask text, auxiliary cross-entropy on FAST actions, and flow matching with coefficient 10. Cross-entropy is averaged over non-padding tokens separately for each AR target. No auxiliary action token is exposed to the continuous action expert. Set `--model.fast-action-length 0` on the training command for the text-and-flow ablation. The full preset uses the official `physical-intelligence/fast` tokenizer for training. Use `--model.fast-processor-path /path/to/tokenizer` for a local copy. The decoder uses the existing tied language embedding table, so the base parameter tree loads directly.

```bash
python scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_xlerobot_subtasks \
  --policy.dir checkpoints/pi05_xlerobot_subtasks/xlerobot-subtasks/STEP
```

Replace `STEP` with the saved checkpoint step. Supply `images` with `head_rgb`, `left_wrist`, and `right_wrist`, the 12 joint readings in `state`, and the overall `prompt`. Each `infer` call decodes one subtask greedily and returns its text in `subtask` alongside the continuous `actions` chunk. The client decides how many actions to execute before requesting a fresh observation. There is no shared plan cache between clients. The public policy reports an error for an empty or unterminated subtask. Simulated block identities, phase, layer and material are used only by the offline labeler.

This implements hierarchical robot post-training and inference. The authors’ heterogeneous pretraining corpus, high-level annotations and private deployment weights are outside this release.
