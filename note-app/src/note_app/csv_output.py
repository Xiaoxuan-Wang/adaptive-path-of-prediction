"""Version 1 of the public, three-column CSV."""

import csv
import io

CSV_COLUMNS = ("deletion_rank", "retention_score", "reconstruction_ce")


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for rank, retention, ce in rows:
        writer.writerow((rank, f"{retention:.9g}", "" if ce is None else f"{ce:.9g}"))
    return stream.getvalue().encode()
