"""Nearest enrollment template matching, using dlib Euclidean distance."""

import numpy as np


def match_probes(rows, features, mode):
    gallery = [r for r in rows if r["role"] == "gallery"
               and features[r["source_id"]]["unmasked"]["status"] == "ok"]
    expected = {r["identity"] for r in rows if r["role"] == "gallery"}
    missing = expected - {r["identity"] for r in gallery}
    if missing:
        raise ValueError(f"No successful enrollment images for {sorted(missing)}")
    matrix = np.array([features[r["source_id"]]["unmasked"]["embedding"] for r in gallery])
    predictions = []
    for row in rows:
        if row["role"] != "probe":
            continue
        feature = features[row["source_id"]][mode]
        prediction = {**row, "mode": mode, "status": feature["status"],
                      "nearest_identity": None, "distance": None}
        if feature["status"] == "ok":
            distances = np.linalg.norm(matrix - np.asarray(feature["embedding"]), axis=1)
            index = int(np.argmin(distances))
            prediction.update(nearest_identity=gallery[index]["identity"],
                              distance=float(distances[index]))
        predictions.append(prediction)
    return predictions, {
        "requested_templates": sum(r["role"] == "gallery" for r in rows),
        "successful_templates": len(gallery), "enrolled_identities": len(expected)}
