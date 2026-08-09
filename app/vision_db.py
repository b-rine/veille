from app.db import get_conn


def insert_detection_request(
    detections: list, detection_count: int, latency_ms: float
) -> int | None:
    with get_conn() as conn:
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO detection_requests (detection_count, latency_ms) VALUES (%s, %s) RETURNING id",
                (detection_count, latency_ms),
            )
            request_id = cur.fetchone()[0]
            cur.executemany(
                """INSERT INTO detections
                   (request_id, class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                [(request_id, d.class_name, d.confidence, *d.bbox) for d in detections],
            )
            return request_id


def fetch_recent_detection_stats(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, detection_count FROM detection_requests ORDER BY ts DESC LIMIT %s",
                (window,),
            )
            requests = cur.fetchall()
            if not requests:
                return []
            request_ids = [r[0] for r in requests]
            counts_by_id = dict(requests)
            cur.execute(
                "SELECT request_id, class_name, confidence FROM detections WHERE request_id = ANY(%s)",
                (request_ids,),
            )
            detections_by_request: dict[int, list[tuple[str, float]]] = {
                rid: [] for rid in request_ids
            }
            for request_id, class_name, confidence in cur.fetchall():
                detections_by_request[request_id].append((class_name, confidence))
            return [
                {
                    "detection_count": counts_by_id[rid],
                    "confidences": [c for _, c in detections_by_request[rid]],
                    "class_names": [c for c, _ in detections_by_request[rid]],
                }
                for rid in request_ids
            ]


def fetch_reference_detection_stats() -> dict:
    with get_conn() as conn:
        if conn is None:
            return {
                "detection_counts_by_image": {},
                "confidences": [],
                "class_names": [],
            }
        with conn.cursor() as cur:
            cur.execute(
                "SELECT image_name, class_name, confidence FROM reference_detections"
            )
            rows = cur.fetchall()
            counts_by_image: dict[str, int] = {}
            confidences = []
            class_names = []
            for image_name, class_name, confidence in rows:
                counts_by_image[image_name] = counts_by_image.get(image_name, 0) + 1
                confidences.append(confidence)
                class_names.append(class_name)
            return {
                "detection_counts_by_image": counts_by_image,
                "confidences": confidences,
                "class_names": class_names,
            }


def seed_reference_detections_if_empty():
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_detections")
            if cur.fetchone()[0] > 0:
                return
            from ultralytics import ASSETS

            from app.vision_model import detect

            image_paths = sorted(ASSETS.glob("*.jpg"))
            rows = []
            for image_path in image_paths:
                for d in detect(str(image_path)):
                    rows.append((image_path.name, d.class_name, d.confidence))
            cur.executemany(
                "INSERT INTO reference_detections (image_name, class_name, confidence) VALUES (%s, %s, %s)",
                rows,
            )
            print(
                f"Seeded {len(rows)} reference detections from {len(image_paths)} bundled images"
            )


def insert_detection_embedding(request_id: int, embedding: list[float]) -> None:
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO detection_embeddings (request_id, embedding) VALUES (%s, %s)",
                (request_id, embedding),
            )


def fetch_recent_embeddings(window: int) -> list[list[float]]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                """SELECT de.embedding
                   FROM detection_embeddings de
                   JOIN detection_requests dr ON dr.id = de.request_id
                   ORDER BY dr.ts DESC
                   LIMIT %s""",
                (window,),
            )
            return [list(row[0]) for row in cur.fetchall()]


def fetch_reference_embeddings() -> list[list[float]]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT embedding FROM reference_embeddings")
            return [list(row[0]) for row in cur.fetchall()]


def seed_reference_embeddings_if_empty():
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_embeddings")
            if cur.fetchone()[0] > 0:
                return
            from ultralytics import ASSETS

            from app.vision_model import embed

            image_paths = sorted(ASSETS.glob("*.jpg"))
            rows = [
                (image_path.name, embed(str(image_path))) for image_path in image_paths
            ]
            cur.executemany(
                "INSERT INTO reference_embeddings (image_name, embedding) VALUES (%s, %s)",
                rows,
            )
            print(
                f"Seeded {len(rows)} reference embeddings from {len(image_paths)} bundled images"
            )
