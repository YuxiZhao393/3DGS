"""Normalize COLMAP image identities without changing poses, cameras or tracks."""
import json
from pathlib import Path
import struct


def normalize_colmap_names(directory, input_names):
    directory=Path(directory)
    path=directory/'images.bin'
    expected=set(input_names)
    seen=set();mapping=[]
    temporary=directory/'images.normalized.tmp'
    try:
        with path.open('rb') as source,temporary.open('wb') as output:
            header=source.read(8)
            if len(header)!=8:raise ValueError('Truncated COLMAP image count')
            count=struct.unpack('<Q',header)[0];output.write(header)
            for _ in range(count):
                pose=source.read(64)
                if len(pose)!=64:raise ValueError('Truncated COLMAP image pose')
                name_bytes=bytearray()
                while True:
                    char=source.read(1)
                    if not char:raise ValueError('Truncated COLMAP image name')
                    if char==b'\0':break
                    name_bytes.extend(char)
                original=name_bytes.decode('utf8')
                canonical=Path(original).name
                if canonical not in expected or canonical in seen:
                    raise ValueError('Unknown or ambiguous image identity: '+original)
                seen.add(canonical)
                tracks_header=source.read(8)
                if len(tracks_header)!=8:raise ValueError('Truncated COLMAP track count')
                track_count=struct.unpack('<Q',tracks_header)[0]
                track_bytes=source.read(24*track_count)
                if len(track_bytes)!=24*track_count:raise ValueError('Truncated COLMAP tracks')
                output.write(pose);output.write(canonical.encode()+b'\0')
                output.write(tracks_header);output.write(track_bytes)
                mapping.append(dict(original=original,canonical=canonical))
            if source.read(1):raise ValueError('Unexpected trailing COLMAP image data')
        backup=directory/'images_original_colmap_names.bin'
        if backup.exists():raise FileExistsError('Native export backup already exists')
        # This directory is a newly created experiment output, not the raw dataset.
        path.rename(backup);temporary.rename(path)
        (directory/'image_identity_map.json').write_text(json.dumps(mapping,indent=2)+'\n')
        return dict(images=count,renamed=sum(r['original']!=r['canonical'] for r in mapping),
                    pose_and_track_bytes_unchanged=True)
    except BaseException:
        if temporary.exists():temporary.unlink()
        raise
