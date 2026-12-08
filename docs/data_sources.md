# Data sources and licences

Rule (brief §5): every dataset is recorded here **before** it is downloaded. Each image is tagged with its source and licence. Datasets that are academic / non-commercial may be used only for research experiments, **never for the shipped model**, unless we get written permission. No YouTube or other scraped video for training.

Status values: `planned` → `licence verified` → `downloaded (DVC version)`.

| Source | What it has | Licence (as published) | Commercial use? | Status |
|---|---|---|---|---|
| Roboflow: [Indian Roads Detection](https://universe.roboflow.com/indian-road-dataset/indian-roads-detection) (`indian-road-dataset/indian-roads-detection`) | Indian road scenes, 2,618 source images, 47 classes. Mostly vehicles; animals rare (box counts: Cattle 144, Dog 44, Camel 11, Goat 10, Horse 3). Versions 5–7 drop all animal labels → use **version 4** (228 test images). All versions stretched to 640×640 | CC BY 4.0 (Roboflow API, checked 2026-12-08). Attribution: "Indian road Dataset, Roboflow Universe" | yes, with attribution | downloaded 2026-12-08 → `ml/datasets/indian_roads_detection_v4` (not yet in DVC) |
| Roboflow: [indian road obstacles](https://universe.roboflow.com/priyankarworkspace/indian-road-obstacles) (`priyankarworkspace/indian-road-obstacles`) | Indian road scenes, 502 source images: person, car, auto, two-wheeler, bus, dog 73, truck, cow 45, rickshaw, cat… Latest version 6 (47 test images), stretched to 640×640 | CC BY 4.0 (Roboflow API, checked 2026-12-08). Attribution: "priyankarworkspace, Roboflow Universe" | yes, with attribution | downloaded 2026-12-08 → `ml/datasets/indian_road_obstacles_v6` (not yet in DVC) |
| Roboflow: [Stray Animal Detection](https://universe.roboflow.com/rep-rxi6f/stray-animal-detection) | person, dog, cat; street scenes (not verified as road/dashcam), stretched to 640×352 | CC BY 4.0 (Roboflow API, checked 2026-12-08) | yes, with attribution | candidate (dogs) |
| Roboflow: [Indian Cows](https://universe.roboflow.com/aceofstades/indian-cows-jkbqs) | cattle breeds (Gir, Hallikar, …), mostly farm close-ups, not road scenes | CC BY 4.0 (Roboflow API, checked 2026-12-08) | yes, with attribution | not suitable for road test set; maybe for training variety |
| India Driving Dataset (IDD), IIIT Hyderabad | Indian road scenes, vehicles, some animals; drivable-area labels | to verify on the IDD site | to verify | planned |
| DriveIndia (TiHAN, IIT Hyderabad) | single "animal" class, little night data | to verify | to verify | planned |
| COCO 2017 | cow, sheep, horse, dog, elephant, vehicles | annotations CC BY 4.0; images under various Flickr licences | to verify per image | planned |
| Open Images V7 | many animal/vehicle classes incl. goat, camel, pig | annotations CC BY 4.0; images listed as CC BY 2.0 | to verify | planned |
| Mendeley street-animal detection dataset | street animals | to verify on the dataset page | to verify | planned |
| Own dashcam footage (day / dusk / night) | our target domain | ours | yes | not started |
| Teledyne FLIR ADAS (thermal) | thermal driving images | to verify | to verify | Phase 2 only |

Downloads are recorded per dataset in `ml/datasets/<name>/SOURCE.json`. DVC tracking starts in M2. The "licence" column must be filled from each dataset's own page (with the date checked) before download.

## Sample media used for smoke tests only (not for training or metrics)

- `bus.jpg` and `zidane.jpg` shipped inside the Ultralytics package (AGPL-3.0), used to verify the ONNX export and the browser pipeline.
