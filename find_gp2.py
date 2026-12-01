import requests

URL = "https://cvit.iiit.ac.in/images/datasets/IDDPed/Videos/gp_set_0002.tar"

offset = 0
total_size = 0

# We only need to scan the tar headers.
# First get the actual tar size.
r = requests.head(URL)
total_size = int(r.headers["Content-Length"])

print("Total TAR size:", total_size)

while offset < total_size:
    end = offset + 511

    r = requests.get(
        URL,
        headers={"Range": f"bytes={offset}-{end}"},
        timeout=30
    )

    header = r.content

    if len(header) < 512:
        break

    # Empty tar block = end of archive
    if header == b"\x00" * 512:
        break

    name = header[:100].rstrip(b"\x00").decode("utf-8", errors="ignore")

    size_field = header[124:136].rstrip(b"\x00").strip()

    try:
        size = int(size_field, 8)
    except ValueError:
        break

    print(offset, size, name)

    if name.lower().endswith(".mp4"):
        print("*** VIDEO FOUND ***")
        print("FILE:", name)
        print("START:", offset + 512)
        print("END:", offset + 512 + size - 1)
        print("SIZE:", size)
        print()

    # Move to the next tar entry
    offset += 512 + ((size + 511) // 512) * 512
