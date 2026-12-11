## Coming from 1.0.6 or 1.0.7? Install this one by hand

In 1.0.6 and 1.0.7, *Install now* downloaded and checked the update and then did nothing. Those versions cannot
install it by themselves, so this once:

1. Close the viewer.
2. Download **SoEasy-DICOM-Viewer-1.0.8-Setup-x64.exe** from the *Assets* of
   [this release](https://github.com/TrithoneSE/SoEasy-DICOM-Viewer/releases/latest) and run it.
   It installs over the old version; colour presets and settings are kept.

From 1.0.8 on, updates install from inside the viewer again (*Help → Check for updates*).

## What's new in 1.0.8

- **Updating from inside the viewer works**: the step that runs the installer after the viewer has closed now starts
  for real (in 1.0.6 / 1.0.7 it ended at once, without a message). It is now covered by a test that runs it.
- **CTA in 3D: the ICA through the skull base and a giant aneurysm** (desktop and web). With a plain scan in the study:
  - the plain scan is now lined up to the voxel, slab by slab: one 1-2 voxels off still looked lined up, and the ICA's
    lumen in the carotid canal then lay on the plain scan's bone and came out as bone (the ICA cut at the skull base,
    in pieces on both sides);
  - the ICA's lumen in its canal, joined to the lumen that enhanced, stays vessel where the plain scan blurs the canal
    wall into it;
  - with an arterial and a venous series, a giant aneurysm against the skull base is no longer taken for a sinus
    because of where it lies: what washes out like the patient's neck arteries stays an artery (it was painted blue in
    *Arteries / Veins*);
  - a lumen brighter than 420 HU is drawn: with the bone in its own domain, *Vessels only* keeps its colour up to
    800 HU (as *Vessels + Bone* did). An ICA of 410-450 HU was see-through at its brightest and came out as a speckled
    shell, cut in places;
  - on the desktop, where a vessel runs along bone, the faint tissue of the bone area beside it no longer draws the
    vessel's surface along the voxel faces;
  - on the web on a phone (the bone area on a 2 × 2 grid), the voxels around a lumen are decided one by one against
    the plain scan, as on the full grid: the cavernous ICA and the neck of an aneurysm on the clinoid were hatched in
    steps of two voxels. At half resolution a vessel voxel keeps its place in the picture (a neck one or two voxels
    wide along bone dropped out). *Full* on a phone now sharpens the picture only, and when 3D on *Full* closed the
    page (an iPhone, a large CTA), the next start goes back to *Auto*.
- **3D movies follow the scalpel**: a snapshot keeps the scalpel's cuts, and a movie shows each cut from its own
  snapshot on (half way to it, like the colours). A movie made after crop, then scalpel showed the head already cut
  from its first frame. Desktop snapshot files keep the cuts; clicking a snapshot still leaves the cuts as they are.
- **3D snapshot movies on the web** (*Movie* in the 3D tools): the camera and the crop box fly through the snapshots,
  colours and cuts change on the way, saved as MP4 (WebM where the browser has no H.264 encoder).
- **MR brain structures on iPhone / iPad / Android** (web): the network now runs on the graphics chip (WebGPU with
  16-bit floats, iOS 26 / Safari 26 and later): one layer at a time, as the desktop does, in about 1.1 GB instead of
  several GB (an iPhone gives a Safari page about 2 GB in all, measured). On a T1 the labels are the computer
  version's in 99.98 % of the brain (Dice 0.9995-1.0 per structure); 4 s instead of 36 s on a laptop's graphics.
  The CT ones run there too (below).
- **CT brain structures on iPhone / iPad / Android** (web, experimental): the three networks run on the graphics chip
  the same way, one layer at a time in 16-bit with 32-bit sums, in about 0.9 GB instead of ~3 GB (the 58 MB model is
  downloaded once). On a head CT the labels are the computer version's in 99.77 % of the brain (Dice 0.988-0.999 per
  structure); 14 s instead of 51 s on a laptop, 23 s from tapping Brain on an iPhone (the networks 15 s). A 16-bit simulation on two more head CTs: 98.9 and 99.8 % (the 3rd
  ventricle's Dice 0.95 on one). A very large head box (over 5.8 million voxels) still needs a computer.
- **Brain structures only** in the 3D presets (web), once a series has its brain structures: the scan itself is
  hidden and only the structures show (it took the TOF preset to hide the rest).
- The installer is now called `SoEasy-DICOM-Viewer-x.y.z-Setup-x64.exe`.

Everything new in 1.0.7 (brain structures of MR and CT heads, MR in 3D, web 3D) is in this version too.
