"""Convert candidate feature CSVs to Parquet beside their inputs."""

import argparse
from contextlib import closing
from glob import glob
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from .feature_files import CHUNK_ROWS, ROW_COLUMNS, FeatureFile, metadata_path


def convert(path, *, overwrite=False, chunksize=CHUNK_ROWS):
    path = Path(path)
    output = path.with_suffix(".parquet")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV feature file, got {path}.")
    if output.exists() and not overwrite:
        print(f"Skipping {output} (already exists)", flush=True)
        return output

    source = FeatureFile(path)
    source.require(ROW_COLUMNS)
    sidecar = metadata_path(path)
    rows = 0
    with TemporaryDirectory(dir=path.parent, prefix=".to_parquet-") as work:
        temporary = Path(work) / output.name
        with closing(source.batches(source.columns, chunksize=chunksize, compact_flags=True)) as batches:
            first = pa.Table.from_pandas(next(batches), preserve_index=False)
            with pq.ParquetWriter(temporary, first.schema, compression="zstd") as writer:
                writer.write_table(first)
                rows += first.num_rows
                del first
                for batch in batches:
                    writer.write_table(pa.Table.from_pandas(batch, schema=writer.schema, preserve_index=False))
                    rows += len(batch)

        if sidecar.is_file():
            temp_meta = metadata_path(temporary)
            copyfile(sidecar, temp_meta)
            temp_meta.replace(metadata_path(output))
        temporary.replace(output)
        if not sidecar.is_file() and overwrite:
            metadata_path(output).unlink(missing_ok=True)
    print(f"{path.name}: {rows:,} rows, {path.stat().st_size / 1e6:.1f} MB CSV -> "
          f"{output.stat().st_size / 1e6:.1f} MB Parquet", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="CSV feature files or glob patterns")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--chunksize", type=int, default=CHUNK_ROWS)
    args = parser.parse_args(argv)
    if args.chunksize < 1:
        parser.error("--chunksize must be positive")
    for item in args.csv:
        paths = sorted(glob(item))
        if not paths:
            parser.error(f"No CSV files match {item}")
        for path in paths:
            if Path(path).name.endswith(".queries.csv"):
                continue  # build_dataset's query summary, also matched by *.csv
            convert(path, overwrite=args.overwrite, chunksize=args.chunksize)


if __name__ == "__main__":
    main()
