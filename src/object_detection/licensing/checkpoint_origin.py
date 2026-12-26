from dataclasses import dataclass
from urllib.parse import SplitResult, urlsplit


@dataclass(frozen=True, kw_only=True)
class CheckpointOrigin:
    """
    Who made a family of checkpoints and where it is described, for the attribution their licenses require.

    Attributes
    ----------
    authors : str
        Authors or organization to credit, e.g. ``"Nicolas Carion et al., Facebook AI Research"``.
    project_url : str
        Page of the project that publishes the original weights and code.
    paper_url : str | None
        Paper describing the model, or None when there is none.

    Raises
    ------
    ValueError
        If ``authors`` is blank or a URL is not an absolute HTTP(S) URL.
    """

    authors: str
    project_url: str
    paper_url: str | None

    def __post_init__(self) -> None:
        if not self.authors.strip():
            raise ValueError("authors must not be blank.")
        for url in (self.project_url, self.paper_url):
            if url is None:
                continue
            parts: SplitResult = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError(f"URLs must be absolute HTTP(S) URLs. got {url!r}")
