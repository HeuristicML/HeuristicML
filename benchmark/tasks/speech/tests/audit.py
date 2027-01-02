from hashlib import sha256

from hlbench.audit import count, number, read, require, same


def check_data(root, manifest, files):
    require(
        files["manifest.json"]
        in [
            "6fc3a7da86ee215e4c002665fd4da5faf5cdca6fb5225064f4207d41d2616bad",
            "054d716b0936acd69d157ebc4b6943143a8d15b680f33f7a8f74dd88fcab5817",
        ],
        "Unexpected pilot manifest",
    )
    expected = {"private/pair_groups.json"}
    for split, row in manifest["splits"].items():
        labels = "private" if split == "test" else split
        index = labels + "/ids.csv"
        expected.add(index)
        require(files[index] == row["ids_sha256"], "Speech identities changed")
        wav = sha256()
        for i in range(row["n"]):
            for folder in (split + "/input", labels + "/s1", labels + "/s2"):
                path = f"{folder}/{i:06d}.wav"
                expected.add(path)
                require(path in files, "Missing speech waveform")
                files.hash_into(path, wav)
        require(wav.hexdigest() == row["wav_sha256"], "Speech waveforms changed")
    groups = read(root / "private/pair_groups.json")
    require(
        set(groups) == {f"{i:06d}.wav" for i in range(3000)}
        and sum(v == "same" for v in groups.values()) == 1486
        and sum(v == "different" for v in groups.values()) == 1514,
        "Invalid speech group mapping",
    )
    return expected


def check_grade(m):
    computed = number(m["output_si_sdr"]) - number(m["input_si_sdr"])
    a, b = m["same_recorded_sex"], m["different_recorded_sex"]
    require((count(a["n"]), count(b["n"])) == (1486, 1514), "Wrong speech groups")
    same(computed, (1486 * number(a["si_sdri"]) + 1514 * number(b["si_sdri"])) / m["n"])
    same(m["score"], computed)


def valid_predictions(phase, files):
    return set(files) == {f"{i:06d}.f32" for i in range(3000)}
