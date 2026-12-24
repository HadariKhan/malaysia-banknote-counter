banknote_300: 300 photos of Malaysian banknotes with labels
============================================================
Source   "Malaysian Banknote" by cashreader on Roboflow Universe, CC BY 4.0, 3,581 photos.
         Exported on 14 December 2026 without pre-processing or augmentation.
Subset   300 photos: 60 with two or three notes, 240 with one note, about 60 notes of each value.
Splits   tuning, validation and test. Photos were grouped by the scene they were taken in
         (30 scenes, sorted by eye), and every scene is in one split only.
Labels   <split>/_annotations.coco.json   box [x, y, width, height] in pixels and value of every note
List     split_list.csv                   split, scene, notes, total and original Roboflow file of each photo
