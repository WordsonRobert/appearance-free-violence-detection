"""Public release identifiers (D-058): the single place the Zenodo record, DOI, repository URL and release tag live.
Used by make_reviewer_notebook.py, make_artifact_docs.py and prepare_public_release.py."""
PUBLIC_URL = "https://github.com/WordsonRobert/appearance-free-violence-detection"
RELEASE_TAG = "v1.0.1"
ZENODO_RECORD = "25705660"  # data deposit (bundles, release manifest, code snapshot); DOI reserved 2026-12-28
DOI = f"10.5281/zenodo.{ZENODO_RECORD}"
DOI_URL = f"https://doi.org/{DOI}"


def zenodo_file(name):
    return f"https://zenodo.org/records/{ZENODO_RECORD}/files/{name}?download=1"
