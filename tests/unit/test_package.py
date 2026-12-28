from pathlib import Path

import flower_inference


def test_package_is_imported_from_src_layout() -> None:
    package_dir = Path(flower_inference.__file__).parent

    assert package_dir.parts[-2:] == ("src", "flower_inference")
