# Labeling Guideline – Gas Cylinder / Pressurized Container Detection
Version 1.0 | Class: `gas_cylinder` (id: 0)

## 1. Objective
Detect cylindrical pressurized containers (gas bottles, propane tanks,
oxygen/acetylene cylinders, fire extinguisher bodies) in waste bunker
and industrial scenes, to prevent incineration of explosive hazards.

## 2. What counts as "gas_cylinder"
- Any rigid, cylindrical metal/composite container with a valve/cap,
  typically used to store pressurized gas (propane, oxygen, acetylene,
  CO2, nitrogen, refrigerant).
- Includes: standing or lying cylinders, small camping gas canisters,
  large industrial tanks, fire extinguishers (body shape matches risk
  profile — same handling precautions apply).
- Includes cylinders **partially occluded** by other debris, as long
  as >= 25% of the object (including a recognizable curvature + valve
  or body silhouette) is visible.

## 3. Bounding Box Rules
- Box must tightly enclose the **visible extent** of the object only
  (do not estimate hidden parts behind occluders).
- For **cut-off objects** at image border: box edge = image edge.
- Minimum visible area: if less than ~1% of image area AND ambiguous
  shape → do NOT annotate (see "Ignore" below).
- One box per distinct cylinder, even if tightly clustered/stacked —
  annotate each individually if boundaries are distinguishable.
- If cylinders are so overlapping that individual boundaries can't be
  determined, annotate the visible cluster as separate best-guess
  boxes using the valve/cap position as the anchor.

## 4. Occlusion / Distance / Blur Handling
- **Occluded (<75% visible)**: label normally, box = visible region.
- **Occluded (<25% visible, shape not confidently recognizable)**: do
  not label.
- **Distant / small objects**: label if shape is still clearly
  cylindrical to a human annotator at full resolution; otherwise skip.
- **Motion blur / low resolution**: label only if silhouette + valve
  area are identifiable without guessing.

## 5. What to IGNORE
- Non-pressurized cylindrical objects clearly identifiable as something
  else (pipes, rolled carpet, wooden logs, drums without valve).
- Cartoon/graphic depictions, icons, or printed images of cylinders
  (e.g. a warning sticker on a wall).
- Reflections or shadows of cylinders.
- Objects where annotator confidence < 70% (when in doubt, skip and
  flag in a `notes.csv` for team review rather than guessing).

## 6. Negative (Control) Images
- Must contain **zero** instances of the target class.
- Should still represent realistic clutter (scrap metal, drums,
  pipes, generic waste) to force the model to learn discriminative
  features, not just "any cylindrical object."
- Corresponding `.txt` label file is created **empty** (0 bytes) —
  not omitted — so the validation script can confirm it was reviewed.

## 7. Format
- YOLO txt: `<class_id> <x_center> <y_center> <width> <height>`
  normalized to [0,1], one line per object, space-separated, class_id=0.

## 8. QA Checklist (per image)
- [ ] Every visible cylinder (per rules above) has exactly one box
- [ ] No box crosses image boundary without justification (cut-off case)
- [ ] No duplicate/near-duplicate boxes for the same object
- [ ] Negative images have an empty label file (not missing)