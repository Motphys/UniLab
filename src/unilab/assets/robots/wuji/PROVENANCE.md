# Wuji Hand assets

Vendored from [wuji-technology/wuji-hand-description](https://github.com/wuji-technology/wuji-hand-description)
`wuji_hand_description` 0.2.4 (MIT, see `LICENSE`). `mjcf/right.xml` carries
20 joints, 20 `<position>` actuators with the vendor kp/kv/ctrlrange/forcerange,
and STL collision meshes grouped with contype/conaffinity 1 and 2. UniLab adds
the `home` keyframe and two frame-position sensors in the MJCF. Their sites
are the centres of the local, axis-aligned bounding boxes of the thumb and
middle finger tip collision meshes. The task scene adds the lift drive and floor.
