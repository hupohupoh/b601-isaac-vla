# Source-specific arm action directions v3

User approved reversing the verified axes and then reporting unresolved issues. Apply only action J3/J4/J5 for source4 and J1/J2/J6 for source9. State, all gripper values and other sources remain unchanged from v2. Do not mistake this source-internal direction mapping for a cross-source physical zero calibration.

- [x] Write failing tests for signed reversal, untouched gripper/other axes, input immutability and double-application rejection.
- [x] Create a separate v3 copy from v2. Regenerate affected action episode/global statistics and record exact source/axis metadata. Preserve originals, v1/v2, time, videos, labels and state.
- [x] Extend roundtrip validation for the source-specific arm action signs, run full official loader checks and regression tests, and compare v2/v3 unchanged columns and video hashes.
- [x] Update the existing corrected-viewer launchers to v3, preserve explicit v2/original launchers, and publish remaining issues with an evidence boundary.
- [x] Commit and push code/results. No training, motor access or guessed offsets.
