import requests

URL = "https://cvit.iiit.ac.in/images/datasets/IDDPed/Videos/gp_set_0001.tar"

targets = {
    "gp_set_0001/gp_set_0001_vid_0001.MP4",
    "gp_set_0001/gp_set_0001_vid_0002.MP4",
}

offset = 0
total_size = 9063769088

while offset < total_size:

    r = requests.get(
        URL,
        headers={"Range": f"bytes={offset}-{offset + 511}"},
        timeout=30
    )

    if r.status_code != 206:
        print("ERROR:", r.status_code)
        break

    header = r.content

    if len(header) != 512:
        print("Invalid header at:", offset)
        break

    name = header[:100].rstrip(b"\0").decode(
        "utf-8", errors="replace"
    )

    if not name:
        print("End of archive")
        break

    size_text = header[124:136].rstrip(b"\0").strip()

    try:
        size = int(size_text, 8)
    except ValueError:
        print("Could not read size:", offset, name)
        break

    print(offset, size, name)

    if name in targets:
        data_start = offset + 512
        data_end = data_start + size - 1

        print("\n*** FOUND ***")
        print("FILE:", name)
        print("START:", data_start)
        print("END:", data_end)
        print("SIZE:", size)
        print()

        targets.remove(name)

        if not targets:
            print("BOTH VIDEOS FOUND!")
            break

    offset += 512 + ((size + 511) // 512) * 512

print("\nRemaining:", targets)
