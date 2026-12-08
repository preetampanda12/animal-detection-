# Data sources and licences

Rule (brief §5): every dataset is recorded here **before** it is downloaded. Each image is tagged with its source and licence. Datasets that are academic / non-commercial may be used only for research experiments, **never for the shipped model**, unless we get written permission. No YouTube or other scraped video for training.

Status values: `planned` → `licence verified` → `downloaded (DVC version)`.

| Source | What it has | Licence (as published) | Commercial use? | Status |
|---|---|---|---|---|
| Roboflow Universe Indian-road datasets (e.g. "Indian Roads Detection") | cattle, dog, goat, camel, horse, vehicles | per-dataset, shown on each dataset page | to verify per dataset | planned (needs Roboflow API key) |
| India Driving Dataset (IDD), IIIT Hyderabad | Indian road scenes, vehicles, some animals; drivable-area labels | to verify on the IDD site | to verify | planned |
| DriveIndia (TiHAN, IIT Hyderabad) | single "animal" class, little night data | to verify | to verify | planned |
| COCO 2017 | cow, sheep, horse, dog, elephant, vehicles | annotations CC BY 4.0; images under various Flickr licences | to verify per image | planned |
| Open Images V7 | many animal/vehicle classes incl. goat, camel, pig | annotations CC BY 4.0; images listed as CC BY 2.0 | to verify | planned |
| Mendeley street-animal detection dataset | street animals | to verify on the dataset page | to verify | planned |
| Own dashcam footage (day / dusk / night) | our target domain | ours | yes | not started |
| Teledyne FLIR ADAS (thermal) | thermal driving images | to verify | to verify | Phase 2 only |

Nothing in this table is downloaded yet. The "licence" column must be filled from each dataset's own page (with the date checked) before download.

## Sample media used for smoke tests only (not for training or metrics)

- `bus.jpg` and `zidane.jpg` shipped inside the Ultralytics package (AGPL-3.0), used to verify the ONNX export and the browser pipeline.
