## Coming from 1.0.6 or 1.0.7? Install this one by hand

In 1.0.6 and 1.0.7, *Install now* downloaded and checked the update and then did nothing. Those versions cannot
install it by themselves, so this once:

1. Close the viewer.
2. Download **SoEasy-DICOM-Viewer-1.0.9-Setup-x64.exe** from the *Assets* of
   [this release](https://github.com/TrithoneSE/SoEasy-DICOM-Viewer/releases/latest) and run it.
   It installs over the old version; colour presets and settings are kept.

From 1.0.8 on, updates install from inside the viewer (*Help → Check for updates*).

## What's new in 1.0.9

- **Surgical knife** in 3D (desktop and web, *Knife*, K): draw around the opening and each stroke takes only the next
  layer under it, along the line of sight: the scalp down to the bone, then the bone flap (a craniotomy), then what
  lies on the brain, down to its surface. The brain itself is never cut. *Depth* (▾ next to Knife on the desktop, the
  menu beside it on the web) takes more in one stroke: *Skin only*, *Skin + bone* or *Down to the brain*. On CT the
  last layer needs *Brain* first; on MR (bone does not show) each stroke goes down to the brain. Undo, snapshots and
  movies keep the knife's cuts like the scalpel's.
- **Vessels with the brain structures and a tumour** (desktop): *Brain* hid the volume so the head would not cover
  the brain, and the vessels went with it. With a vessels-only preset the volume now stays, and choosing a preset
  after *Brain* shows the volume again.
- **CT brain structures on a computer** (web): on the graphics chip as on phones, about 20 s instead of a minute or
  more, with a percentage. Without WebGPU it runs on the processor with all its threads (on a first visit the page
  reloads once to get them) and shows a percentage too. The model download shows its progress.
- **CT brain structures are a little faster on the desktop**: the clean-up after the network takes 1.5 s instead of
  2.8 s and about 650 MB less memory, with the same labels.
- **Phones** (web): the tool rows show ‹ › where more tools are hidden (it was not obvious that they scroll sideways).
  A second tap on a menu's button closes it; while something loads, the screen behind the loading box can no longer
  be tapped (tapping 3D during *Brain* stopped it).
- The knife has its own icon on the desktop.

Everything new in 1.0.8 (updating from inside the viewer, CTA in 3D through the skull base, movies with the scalpel's
cuts, brain structures on phones) is in this version too.
