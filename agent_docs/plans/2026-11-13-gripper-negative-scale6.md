# Approved gripper-negative / scale-six revision

User authorized making positive gripper values negative, retaining negative values, and multiplying only previously unscaled recorded gripper actions by six.

- [x] Test the transformation: state=-abs(state), action=-abs(action)*source_scale; scale six only for sources4/9, one for3/5/7. Leave first six columns unchanged. No clipping or wrapping. Preserve inputs and reject double application.
- [x] Generate new independent 30Hz datasets under processed_30hz_gripper_negative_v2. Reuse complete v1 copies for3/5/7 without another video encoding; use the established export for30Hz sources4/9, then revise the gripper column and regenerate episode/global statistics. Sources1/6/8 remain skipped for unconfirmed units.
- [x] Extend source-roundtrip validation to account for the post-resampling gripper map. Validate all rows, camera metadata, task hashes and official LeRobot image/state/future-action reads.
- [x] Publish a concise Chinese result with exact formulas and degree/radian ranges, unchanged arm-column evidence, original/v1 integrity, and the fact that native-limit clipping and whole-arm coordinate mapping were not applied.
- [x] Commit and push reproducible code and configuration; do not train or connect motors.
