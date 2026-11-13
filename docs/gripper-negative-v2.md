# User-approved gripper sign and scale revision

The v2 datasets live at `D:/B601_full_datasets_20261113/processed_30hz_gripper_negative_v2`.

Processed sources: 3/4/5/7/9, 370 episodes, 564,453 rows. Sources1/6/8 remain skipped for unresolved units/definitions. Task selection and instructions remain unchanged.

After temporal resampling and radians conversion, gripper state is `-abs(state)`, gripper action is `-abs(action)*6` for4/9 and `-abs(action)` for3/5/7. Only the gripper column changes. There is no extra clipping: source4 action reaches -278.4 degrees before native driver limits. First-six-axis source coordinates remain as before, with no asserted whole-arm DM calibration.

`scripts/revise_gripper_angles.py` builds v2 in an empty destination. It copies existing v1 datasets3/5/7, exports30Hz raw4/9 into a controlled private stage, regenerates numeric statistics after the gripper revision and publishes only completed directories. Inputs with a prior gripper_mapping marker are rejected to prevent double scaling. Source definitions and exact formula are stored in each source_contract.json.

```powershell
python scripts/revise_gripper_angles.py --raw-root D:\B601_full_datasets_20261113 --baseline D:\B601_full_datasets_20261113\processed_30hz_motor_angles_v1 --output D:\B601_full_datasets_20261113\processed_30hz_gripper_negative_reproduction
python scripts/validate_datasets_30hz.py --output D:\B601_full_datasets_20261113\processed_30hz_gripper_negative_reproduction
```

The existing viewer launcher selects corrected v2; a separate original-data launcher remains for comparison. CLI `--processed-root` makes the viewer read output metadata/radian units and processed camera names without a new GUI control. Human observation records identify the loaded view_variant and actual dataset path.

This revision does not normalize physical gripper widths, modify original recordings, select tasks, train a policy, infer native-limit clipping, or fix first-six-axis coordinates.
