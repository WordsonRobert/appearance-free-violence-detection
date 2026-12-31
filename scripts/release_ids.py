"""Public release identifiers (D-058, D-060): the single place the Zenodo record, DOI, repository URL and tags live.
Used by make_reviewer_notebook.py, make_artifact_docs.py and prepare_public_release.py."""
PUBLIC_URL = "https://github.com/WordsonRobert/appearance-free-violence-detection"
PAPER_TITLE = "How Far Can Geometry Go? Cross-Dataset Transfer of Appearance-Free Violence Detection"
RELEASE_TAG = "v1.1.0"  # code of this release
BUNDLE_TAG = "v1.0.1"  # release whose Zenodo record serves the bundles (unchanged since v1.0.0)
ZENODO_RECORD = "25715950"  # Zenodo record of BUNDLE_TAG; documents cite CONCEPT_DOI, which resolves to the latest
DOI = f"10.5281/zenodo.{ZENODO_RECORD}"
CONCEPT_DOI = "10.5281/zenodo.25705659"  # all versions; resolves to the latest
# commits of the private working repository named by the integrity statements (tags are not in the public history)
FROZEN = {"SAP-v2.0": "f489d3f70aa6", "pre-unblind": "b7f44a711ccf"}
PREVIOUS = {"v1.0.0": "10.5281/zenodo.25705660"}
DOI_URL = f"https://doi.org/{DOI}"


def zenodo_file(name):
    return f"https://zenodo.org/records/{ZENODO_RECORD}/files/{name}?download=1"
