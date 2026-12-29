import pickle
import sqlite3

import numpy as np
import pytest

from hsview import annotations as ann_io
from hsview.annotations import Annotation, AnnotationStore
from hsview.demo import make_demo_cube
from hsview.io import Cube, LoadError, cube_from_dict, is_label_image, load_cube, load_filter, resolve_image_id, save_cube, unpack_raw_frame
from hsview.processing import (
    apply_filter, band_image, compose, contrast_bias_lut, parse_band_spec, pixel_spectrum, polygon_pixels, rect_pixels,
)


@pytest.fixture
def demo():
    ref, wl, lbl, rgb = make_demo_cube(rows=40, cols=52, n_bands=30)
    return ref, wl, lbl, rgb


def _pickle(tmp_path, obj, name="c.pkl"):
    p = tmp_path / name
    p.write_bytes(pickle.dumps(obj))
    return p


# ------------------------------------------------------------------ loading
def test_pickle_ref_wavelengths_lbl(tmp_path, demo):
    ref, wl, _, rgb = demo
    cube = load_cube(_pickle(tmp_path, {"ref": ref, "wavelengths": wl, "lbl": rgb}))
    assert cube.shape == ref.shape
    np.testing.assert_allclose(cube.band_axis, wl)
    np.testing.assert_array_equal(cube.reference, rgb)


@pytest.mark.parametrize("extra", [{}, {"wavelengths": None}])
def test_pickle_without_wavelengths_uses_index(tmp_path, demo, extra):
    ref = demo[0]
    cube = load_cube(_pickle(tmp_path, {"ref": ref, **extra}))
    assert cube.wavelengths is None and cube.reference is None
    np.testing.assert_array_equal(cube.band_axis, np.arange(ref.shape[2]))


def test_pickle_wrong_length_wavelengths_fall_back(tmp_path, demo):
    cube = load_cube(_pickle(tmp_path, {"ref": demo[0], "wavelengths": [1, 2, 3]}))
    assert cube.wavelengths is None and "wavelength_warning" in cube.metadata


def test_pickle_hypercube(tmp_path, demo):
    ref, wl, *_ = demo
    cube = load_cube(_pickle(tmp_path, {"hypercube": ref, "wavelengths": wl}))
    np.testing.assert_array_equal(cube.data, ref)


def test_pickle_raw_frame(tmp_path):
    rng = np.random.default_rng(1)
    sensor = rng.integers(0, 4096, size=(8, 12), dtype=np.uint16)
    frame = sensor.view(np.uint8).reshape(8, 24)  # little-endian byte pairs, as the camera stores them
    webcam = np.zeros((4, 6, 3), np.uint8)
    cube = load_cube(_pickle(tmp_path, {"frame": frame, "webcam": webcam}))
    assert cube.shape == (4, 6, 4)
    np.testing.assert_array_equal(cube.data[:, :, 0], sensor[::2, ::2])
    np.testing.assert_array_equal(cube.data[:, :, 1], sensor[1::2, ::2])
    np.testing.assert_array_equal(cube.data[:, :, 2], sensor[::2, 1::2])
    np.testing.assert_array_equal(cube.data[:, :, 3], sensor[1::2, 1::2])
    assert cube.band_names == ("red", "green1", "green2", "blue")
    assert cube.reference is not None
    with pytest.raises(LoadError):
        unpack_raw_frame(np.zeros((7, 24), np.uint8))


def test_pickle_errors(tmp_path):
    with pytest.raises(LoadError, match="hypercube"):
        load_cube(_pickle(tmp_path, {"cube": np.zeros((2, 2, 2))}))
    with pytest.raises(LoadError, match="DataLook"):
        load_cube(_pickle(tmp_path, {"angle": 3}))
    (tmp_path / "bad.pkl").write_bytes(b"not a pickle")
    with pytest.raises(LoadError):
        load_cube(tmp_path / "bad.pkl")


def test_mat_v73_and_v5(tmp_path, demo):
    import hdf5storage
    import scipy.io

    ref, wl, _, rgb = demo
    hdf5storage.savemat(str(tmp_path / "a.mat"), {"ref": ref, "wavelengths": wl, "lbl": rgb},
                        format="7.3", matlab_compatible=True)
    cube = load_cube(tmp_path / "a.mat")
    np.testing.assert_allclose(cube.data, ref)
    np.testing.assert_allclose(cube.wavelengths, wl)
    scipy.io.savemat(tmp_path / "b.mat", {"hypercube": ref})
    np.testing.assert_allclose(load_cube(tmp_path / "b.mat").data, ref)


def test_plain_image_is_its_own_reference(tmp_path, demo):
    from PIL import Image

    rgb = demo[3]
    Image.fromarray(rgb).save(tmp_path / "photo.png")
    cube = load_cube(tmp_path / "photo.png")
    assert cube.shape == rgb.shape and cube.band_names == ("red", "green", "blue")
    np.testing.assert_array_equal(cube.reference, rgb)


def test_npy_band_first_is_transposed(tmp_path, demo):
    ref = demo[0]
    np.save(tmp_path / "c.npy", np.moveaxis(ref, 2, 0))
    np.testing.assert_array_equal(load_cube(tmp_path / "c.npy").data, ref)


def test_envi_roundtrip(tmp_path, demo):
    import spectral.io.envi as envi

    ref, wl, *_ = demo
    envi.save_image(str(tmp_path / "c.hdr"), ref, metadata={"wavelength": list(wl), "wavelength units": "nm"})
    cube = load_cube(tmp_path / "c.hdr")
    np.testing.assert_allclose(cube.data, ref)
    np.testing.assert_allclose(cube.wavelengths, wl)
    assert cube.wavelength_units == "nm"


def test_hdf5(tmp_path, demo):
    import h5py

    ref, wl, *_ = demo
    with h5py.File(tmp_path / "c.h5", "w") as f:
        f["data/cube"] = ref
        f["wavelengths"] = wl
    cube = load_cube(tmp_path / "c.h5")
    np.testing.assert_allclose(cube.data, ref)
    np.testing.assert_allclose(cube.wavelengths, wl)


def test_filter_loading(tmp_path, demo):
    n = demo[0].shape[2]
    assert load_filter(_pickle(tmp_path, np.ones(n)), n).shape == (n,)
    assert load_filter(_pickle(tmp_path, np.eye(n)[:, :3]), n).shape == (n, 3)
    with pytest.raises(LoadError):
        load_filter(_pickle(tmp_path, np.ones(n + 1)), n)


def test_resolve_image_id(tmp_path):
    with sqlite3.connect(tmp_path / "image_database.db") as conn:
        conn.execute("create table images (id int, name text, timestamp text, comment text)")
        conn.execute("insert into images values (7, 'IMG_00007.pkl', '', '')")
    assert resolve_image_id(7, str(tmp_path)) == tmp_path / "IMG_00007.pkl"
    with pytest.raises(LoadError):
        resolve_image_id(8, str(tmp_path))


def test_is_label_image():
    assert is_label_image(np.array([[0, 1], [2, 1]]))
    assert not is_label_image(np.random.rand(5, 5))


# --------------------------------------------------------------- processing
def test_band_spec_indices_and_wavelengths(demo):
    ref, wl, *_ = demo
    cube = Cube(ref, wl, "nm")
    np.testing.assert_array_equal(parse_band_spec("3-5, 9", cube), [3, 4, 5, 9])
    sel = parse_band_spec("500-600nm", cube)
    assert wl[sel].min() >= 500 and wl[sel].max() <= 600
    assert len(parse_band_spec("551nm", cube)) == 1
    for bad in ("99", "x"):
        with pytest.raises(ValueError):
            parse_band_spec(bad, cube)
    with pytest.raises(ValueError):
        parse_band_spec("500nm", Cube(ref))


def test_band_image_and_compose(demo):
    ref = demo[0]
    cube = Cube(ref)
    np.testing.assert_allclose(band_image(cube, [1, 2]), ref[:, :, 1] + ref[:, :, 2], rtol=1e-6)
    gray = compose(gray=band_image(cube, [0]))
    assert gray.dtype == np.uint8 and gray.min() == 0 and gray.max() == 255
    rgb = compose(rgb={0: band_image(cube, [0]), 2: band_image(cube, [5])}, scaling="percentile")
    assert rgb.shape == ref.shape[:2] + (3,) and rgb[..., 1].max() == 0
    photo = demo[3]
    np.testing.assert_array_equal(compose(gray=photo), photo)


def test_contrast_bias_lut():
    np.testing.assert_array_equal(contrast_bias_lut(45, 0), np.arange(256))
    assert contrast_bias_lut(45, 100)[0] == 100 and contrast_bias_lut(60, 0)[200] == 255


def test_filter_projection(demo):
    ref = demo[0]
    cube = Cube(ref)
    n = ref.shape[2]
    w = np.linspace(0, 1, n)
    np.testing.assert_allclose(apply_filter(cube, w), ref.astype(float) @ w, rtol=1e-6)
    full = apply_filter(cube, np.eye(n))  # the whole space holds all the energy
    np.testing.assert_allclose(full, 1, rtol=1e-6)


def test_spectra_legacy_semantics(demo):
    ref = demo[0]
    cube = Cube(ref)
    np.testing.assert_allclose(pixel_spectrum(cube, 5.9, 3.2), ref[3, 5])
    assert pixel_spectrum(cube, -1, 0) is None
    # Rectangles include every pixel index between the corners, inclusive.
    assert rect_pixels(cube, (2.0, 3.0), (5.0, 7.0)).shape == (5 * 4, ref.shape[2])
    assert rect_pixels(cube, (5.0, 7.0), (2.0, 3.0)).shape[0] == 20
    assert rect_pixels(cube, (-5, -5), (1.5, 1.5)).shape[0] == 4
    square = [(10, 10), (20, 10), (20, 20), (10, 20)]
    px = polygon_pixels(cube, square)
    assert len(px) == 100
    np.testing.assert_allclose(px.mean(0), ref[10:20, 10:20].reshape(-1, ref.shape[2]).mean(0), rtol=1e-5)


# -------------------------------------------------------------- annotations
def test_store_undo_redo():
    s = AnnotationStore()
    events = []
    s.subscribe(lambda: events.append(1))
    a = s.add("point", 2, [[1, 2]])
    s.add("rect", 0, [[0, 0], [3, 3]])
    s.update({a.id: {"cls": 4, "coords": [[5, 5]]}})
    assert s.get(a.id).cls == 4
    s.undo()
    assert s.get(a.id).cls == 2
    s.undo()
    assert len(s) == 1
    s.redo()
    s.redo()
    assert len(s) == 2 and s.get(a.id).cls == 4
    s.remove([a.id])
    assert len(s) == 1 and len(events) == 8


def _items():
    return [Annotation("point", 1, [[5, 6]]), Annotation("rect", 2, [[2, 2], [6, 7]]),
            Annotation("polygon", 3, [[10, 10], [20, 10], [15, 18]])]


def test_legacy_pickle_roundtrip(tmp_path):
    ann_io.save_annotations(tmp_path / "a.pkl", _items())
    d = pickle.loads((tmp_path / "a.pkl").read_bytes())
    # The original viewer's layout: (x, y, cls) points, (pt1, pt2, cls) rects, version tag.
    assert d["annotation_version"] == "1.0" and d["points"] == [(5.0, 6.0, 1)]
    assert len(d["rects"]) == 1 and d["rects"][0][2] == 2
    back = ann_io.load_annotations(tmp_path / "a.pkl")
    assert [(a.kind, a.cls) for a in back] == [("point", 1), ("rect", 2), ("polygon", 3)]
    np.testing.assert_allclose(back[2].coords, _items()[2].coords)


def test_reads_original_viewer_file(tmp_path):
    legacy = {"points": [(3.0, 4.0, 0)], "rects": [(np.array([1.0, 1.0]), np.array([4.0, 5.0]), 6)],
              "annotation_version": "1.0"}
    items = ann_io.load_annotations(_pickle(tmp_path, legacy, "old.pkl"))
    assert [(a.kind, a.cls) for a in items] == [("point", 0), ("rect", 6)]
    with pytest.raises(LoadError):
        ann_io.load_annotations(_pickle(tmp_path, {"points": []}, "bad.pkl"))


def test_json_roundtrip(tmp_path):
    ann_io.save_annotations(tmp_path / "a.json", _items())
    back = ann_io.load_annotations(tmp_path / "a.json")
    assert [(a.kind, a.cls) for a in back] == [("point", 1), ("rect", 2), ("polygon", 3)]


def test_spectra_outputs(tmp_path, demo):
    ref, wl, *_ = demo
    cube = Cube(ref, wl, "nm", name="demo")
    d = ann_io.annotation_spectra_dict(cube, _items())
    assert d["point_spectra"].shape == (1, ref.shape[2])
    np.testing.assert_allclose(d["point_spectra"][0], ref[6, 5])
    assert d["rect_spectra"][0].shape == (5 * 6, ref.shape[2])
    assert len(d["polygon_spectra"]) == 1 and d["annotation_version"] == "1.0"
    assert ann_io.export_spectra_csv(tmp_path / "s.csv", cube, _items()) == 3
    lines = (tmp_path / "s.csv").read_text().splitlines()
    assert len(lines) == ref.shape[2] + 1 and "Rect" in lines[0]


def test_svd_background_matches_numpy_svd(monkeypatch):
    from hsview.analysis import background
    from hsview.analysis import fit_svd_background, remove_svd_background

    monkeypatch.setattr(background, "CHUNK_PIXELS", 7)  # exercise the block-wise path
    rng = np.random.default_rng(0)
    rows, cols, bands = 9, 11, 6
    data = rng.normal(size=(rows, cols, bands)) + np.linspace(5, 10, bands)
    cube = Cube(data.astype(np.float32), np.linspace(400, 900, bands), "nm", name="c")
    model = fit_svd_background(cube)
    x = np.asarray(cube.data, dtype=np.float64).reshape(-1, bands)
    mu = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    np.testing.assert_allclose(model.mean, mu, rtol=1e-10)
    np.testing.assert_allclose(model.singular_values, s, rtol=1e-8)
    for i in range(bands):  # same directions up to sign
        assert abs(abs(model.components[:, i] @ vt[i]) - 1) < 1e-8
    k = 2
    out = remove_svd_background(cube, k, model=model)
    assert out.shape == cube.shape and out.data.dtype == np.float32
    expected = (x - mu) - (x - mu) @ vt[:k].T @ vt[:k]
    np.testing.assert_allclose(out.data.reshape(-1, bands), expected, atol=1e-5)
    # The residual has nothing left along the background directions.
    assert np.abs(out.data.reshape(-1, bands) @ vt[:k].T).max() < 1e-4
    assert out.metadata["analysis"][-1]["k"] == k
    np.testing.assert_allclose(out.metadata["analysis"][-1]["variance_removed"], (s[:k] ** 2).sum() / (s ** 2).sum())
    with_mean = remove_svd_background(cube, k, add_mean=True, model=model)
    np.testing.assert_allclose(with_mean.data.reshape(-1, bands), expected + mu, atol=1e-4)
    np.testing.assert_allclose(remove_svd_background(cube, 0, model=model).data.reshape(-1, bands), x - mu, atol=1e-5)
    with pytest.raises(ValueError):
        remove_svd_background(cube, bands + 1, model=model)


def test_svd_background_removes_low_rank_background():
    from hsview.analysis import remove_svd_background

    rng = np.random.default_rng(1)
    rows, cols, bands = 30, 30, 20
    wl = np.linspace(0, 1, bands)
    bg_shapes = np.stack([np.exp(-((wl - 0.3) / 0.2) ** 2), np.exp(-((wl - 0.7) / 0.2) ** 2)])
    bg = rng.uniform(5, 50, size=(rows * cols, 2)) @ bg_shapes
    target = np.zeros(bands)
    target[[4, 12]] = [1, -1]  # a sharp feature unlike the background
    data = bg.copy()
    data[:10] += 3 * target
    cube = Cube(data.reshape(rows, cols, bands))
    out = remove_svd_background(cube, 2).data.reshape(-1, bands)
    # Background pixels end up near zero, the target pixels keep a feature at the target bands.
    assert np.abs(out[10:]).max() < 0.5
    assert out[:10, 4].mean() > 1 and out[:10, 12].mean() < -1


def test_save_cube_round_trip(tmp_path):
    from hsview.io import load_cube, save_cube

    data = np.arange(20 * 30 * 6, dtype=np.float32).reshape(20, 30, 6)
    ref = np.zeros((20, 30, 3), np.uint8)
    save_cube(tmp_path / "c.pkl", Cube(data, np.arange(6) * 10.0, reference=ref))
    back = load_cube(tmp_path / "c.pkl")
    np.testing.assert_array_equal(back.data, data)
    np.testing.assert_array_equal(back.wavelengths, np.arange(6) * 10.0)
    assert back.reference.shape == ref.shape


# ------------------------------------------------------------ cube saving
@pytest.mark.parametrize("ext", ["pkl", "npz", "h5"])
def test_save_processed_cube_formats_keep_history(tmp_path, ext):
    from hsview.analysis import remove_svd_background
    from hsview.io import save_cube

    ref, wl, _, rgb = make_demo_cube(rows=20, cols=24, n_bands=12)
    processed = remove_svd_background(Cube(ref, wl, "nm", reference=rgb), 2)
    path = tmp_path / f"cube.{ext}"
    save_cube(path, processed)
    back = load_cube(path)
    np.testing.assert_allclose(back.data, processed.data, rtol=1e-6)
    np.testing.assert_allclose(back.wavelengths, wl)
    np.testing.assert_array_equal(back.reference, rgb)
    assert back.metadata["analysis"][-1]["name"] == "svd_background"
    assert back.metadata["analysis"][-1]["k"] == 2


def test_saved_npz_cube_is_plain_numpy(tmp_path):
    import json

    from hsview.io import save_cube

    data = np.random.default_rng(0).random((5, 6, 4)).astype(np.float32)
    save_cube(tmp_path / "c.npz", Cube(data, None, metadata={"analysis": [{"name": "x"}]}))
    with np.load(tmp_path / "c.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ref"], data)
        assert "wavelengths" not in z.files
        assert json.loads(str(z["processing"])) == [{"name": "x"}]


# ------------------------------------------------------------ segmentation
@pytest.fixture
def seg_cube():
    ref, wl, lbl, rgb = make_demo_cube(n_bands=30)  # 120 x 160
    return Cube(ref, wl, "nm", name="demo", reference=rgb), lbl


def _purity(labels, truth):
    """Fraction of pixels whose region's majority truth label equals their truth label."""
    hit = 0
    for v in np.unique(labels):
        t = truth[labels == v]
        hit += np.bincount(t).max()
    return hit / truth.size


@pytest.mark.parametrize("components,intensity", [(0, "use"), (5, "use"), (5, "ignore"), (5, "ignore_offset")])
def test_unsupervised_kmeans_finds_materials(seg_cube, components, intensity):
    from hsview.analysis import segment_unsupervised

    cube, truth = seg_cube
    seg = segment_unsupervised(cube, n_clusters=4, n_components=components, intensity=intensity)
    assert seg.labels.shape == truth.shape and seg.labels.dtype == np.int32
    assert set(np.unique(seg.labels)) == {1, 2, 3, 4}
    counts = [seg.pixel_counts[v] for v in (1, 2, 3, 4)]
    assert counts == sorted(counts, reverse=True)  # largest region first
    assert _purity(seg.labels, truth) > 0.97
    assert not seg.supervised and seg.annotations is None
    assert seg.mean_spectra[1].shape == (cube.n_bands,)


def test_kmeans_is_reproducible(seg_cube):
    from hsview.analysis import segment_unsupervised

    cube, _ = seg_cube
    a = segment_unsupervised(cube, 5, seed=3)
    b = segment_unsupervised(cube, 5, seed=3)
    np.testing.assert_array_equal(a.labels, b.labels)


def _training():
    # Class 0 (Red) on the background, 1 the disc, 2 the rectangle, 3 the ellipse (see make_demo_cube).
    return [Annotation("rect", 0, [[2, 2], [12, 8]]),
            Annotation("point", 1, [[45, 40]]), Annotation("point", 1, [[46, 41]]),
            Annotation("polygon", 1, [[35, 30], [55, 30], [55, 50], [35, 50]]),
            Annotation("rect", 2, [[90, 80], [120, 100]]),
            Annotation("polygon", 3, [[110, 30], [130, 30], [130, 40], [110, 40]])]


@pytest.mark.parametrize("method", ["nearest_mean", "lda", "knn"])
def test_supervised_methods_classify(seg_cube, method):
    from hsview.analysis import segment_supervised

    cube, truth = seg_cube
    expected = np.where(truth == 0, 1, truth + 1)  # background -> Red (label 1), material m -> label m + 1
    seg = segment_supervised(cube, _training(), method, n_components=5)
    assert seg.supervised and seg.method == method
    assert (seg.labels == expected).mean() > 0.97
    assert seg.label_names == {1: "Red", 2: "Green", 3: "Blue", 4: "Yellow"}
    assert seg.label_colors[1] == (1.0, 0.0, 0.0)
    assert len(seg.annotations) == 6
    assert seg.training_labels[5, 5] == 1 and seg.training_labels[40, 45] == 2
    assert seg.params["training_pixels"]["Blue"] == 31 * 21


def test_supervised_needs_two_classes(seg_cube):
    from hsview.analysis import segment_supervised

    cube, _ = seg_cube
    with pytest.raises(ValueError, match="two classes"):
        segment_supervised(cube, [Annotation("point", 0, [[1, 1]]), Annotation("point", 0, [[500, 500]])])


def test_training_pixels_match_annotation_spectra(seg_cube):
    from hsview.analysis.segmentation import annotation_mask

    cube, _ = seg_cube
    for ann in _training():
        mask = annotation_mask(ann, cube.shape[:2])
        np.testing.assert_allclose(np.sort(cube.data[mask].astype(float).sum(axis=1)), np.sort(ann.pixels(cube).sum(axis=1)))


def test_majority_filter_removes_speckle():
    from hsview.analysis.segmentation import majority_filter

    labels = np.ones((20, 20), np.int32)
    labels[10:, :] = 2
    labels[5, 5] = 3
    out = majority_filter(labels, 3)
    assert out[5, 5] == 1 and (out[:9] == 1).all() and (out[11:] == 2).all()


@pytest.mark.parametrize("ext", ["pkl", "npz"])
def test_segmentation_file_round_trip(tmp_path, seg_cube, ext):
    from hsview.analysis import read_segmentation, save_segmentation, segment_supervised
    from hsview.analysis.segmentation import segmentation_from_dict
    from hsview.io import load_overlay

    cube, truth = seg_cube
    cube.metadata["analysis"] = [{"name": "svd_background", "k": 1}]
    seg = segment_supervised(cube, _training(), n_components=5)
    path = tmp_path / f"seg.{ext}"
    save_segmentation(path, seg)
    d = read_segmentation(path)
    np.testing.assert_array_equal(d["labels"], seg.labels)
    assert list(d["label_values"]) == [1, 2, 3, 4] and d["label_names"] == ["Red", "Green", "Blue", "Yellow"]
    assert d["mean_spectra"].shape == (4, cube.n_bands)
    assert d["supervised"] and d["method"] == "nearest_mean"
    assert d["cube"]["processing"] == [{"name": "svd_background", "k": 1}]
    assert [a["kind"] for a in d["annotations"]] == ["rect", "point", "point", "polygon", "rect", "polygon"]
    assert d["annotations"][3]["xy"] == [[35, 30], [55, 30], [55, 50], [35, 50]]
    np.testing.assert_array_equal(d["training_labels"], seg.training_labels)
    np.testing.assert_allclose(d["wavelengths"], cube.wavelengths)
    # Readable as an overlay and as annotations, and back into a Segmentation.
    np.testing.assert_array_equal(load_overlay(path), seg.labels)
    items = ann_io.load_annotations(path)
    assert [(a.kind, a.cls) for a in items] == [(a.kind, a.cls) for a in seg.annotations]
    back = segmentation_from_dict(d)
    assert back.label_colors == seg.label_colors and len(back.annotations) == 6


def test_segmentation_files_load_with_plain_python(tmp_path, seg_cube):
    import json

    from hsview.analysis import save_segmentation, segment_unsupervised

    cube, _ = seg_cube
    seg = segment_unsupervised(cube, 3)
    save_segmentation(tmp_path / "s.pkl", seg)
    save_segmentation(tmp_path / "s.npz", seg)
    with open(tmp_path / "s.pkl", "rb") as f:
        d = pickle.load(f)
    assert d["format"] == "hsview-segmentation" and d["annotations"] is None
    with np.load(tmp_path / "s.npz") as z:  # allow_pickle defaults to False
        np.testing.assert_array_equal(z["labels"], d["labels"])
        meta = json.loads(str(z["metadata_json"]))
        assert meta["label_names"] == ["Cluster 1", "Cluster 2", "Cluster 3"]
        assert "annotation_kind" not in z.files
    with pytest.raises(LoadError, match="no annotations"):
        ann_io.load_annotations(tmp_path / "s.pkl")


def _relit(cube, offset=False):
    """The same scene under uneven light: every pixel scaled by 0.2-3x (and shifted, if asked)."""
    rows, cols, _ = cube.shape
    rng = np.random.default_rng(1)
    gain = np.exp(rng.uniform(np.log(0.2), np.log(3.0), (rows, cols, 1)))
    gain[:, : cols // 2] *= 0.25  # a strong shadow over the left half
    data = cube.data * gain
    if offset:
        data = data + rng.uniform(-0.3, 0.3, (rows, cols, 1))
    return Cube(data, cube.wavelengths, "nm", name="relit")


@pytest.mark.parametrize("intensity,offset", [("ignore", False), ("ignore_offset", False), ("ignore_offset", True)])
def test_ignoring_intensity_makes_segmentation_brightness_invariant(seg_cube, intensity, offset):
    from hsview.analysis import segment_supervised, segment_unsupervised

    cube, truth = seg_cube
    relit = _relit(cube, offset)
    for method in ("nearest_mean", "lda", "knn"):
        a = segment_supervised(cube, _training(), method, n_components=5, intensity=intensity)
        b = segment_supervised(relit, _training(), method, n_components=5, intensity=intensity)
        assert (a.labels == b.labels).mean() > 0.999, method
        assert b.params["intensity"] == intensity
    a = segment_unsupervised(cube, 4, n_components=5, intensity=intensity)
    b = segment_unsupervised(relit, 4, n_components=5, intensity=intensity)
    assert _purity(b.labels, truth) > 0.97
    assert _purity(a.labels, b.labels) > 0.999  # same regions


def test_using_intensity_is_fooled_by_shadow(seg_cube):
    from hsview.analysis import segment_unsupervised

    cube, truth = seg_cube
    seg = segment_unsupervised(_relit(cube), 4, n_components=5, intensity="use")
    assert _purity(seg.labels, truth) < 0.9


def test_feature_transform_rejects_unknown_intensity_mode():
    from hsview.analysis.segmentation import FeatureTransform

    with pytest.raises(ValueError, match="intensity"):
        FeatureTransform("normalize")


def test_dict_cube_with_few_rows_is_not_transposed():
    ref = np.zeros((10, 30, 20))
    lbl = np.zeros((10, 30, 3), np.uint8)
    cube = cube_from_dict({"ref": ref, "lbl": lbl}, "x")
    assert cube.shape == (10, 30, 20) and cube.reference is not None
    cube = cube_from_dict({"ref": ref, "wavelengths": np.arange(20.0)}, "x")
    assert cube.shape == (10, 30, 20) and cube.wavelengths is not None


@pytest.mark.parametrize("ext", ["pkl", "npz", "h5"])
@pytest.mark.parametrize("extra", ["reference", "wavelengths"])
def test_saved_cube_with_few_rows_reopens_unswapped(tmp_path, ext, extra):
    data = np.arange(10 * 30 * 20, dtype=float).reshape(10, 30, 20)
    value = np.zeros((10, 30, 3), np.uint8) if extra == "reference" else np.arange(20.0)
    path = tmp_path / f"cube.{ext}"
    save_cube(path, Cube(data, **{extra: value}))
    cube = load_cube(path)
    assert np.array_equal(cube.data, data)
    assert np.array_equal(getattr(cube, extra), value)


def test_band_first_dict_cube_is_still_detected():
    cube = cube_from_dict({"ref": np.zeros((4, 30, 20)), "wavelengths": np.arange(4.0)}, "x")
    assert cube.shape == (30, 20, 4) and cube.wavelengths is not None
