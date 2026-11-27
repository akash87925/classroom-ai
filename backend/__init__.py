"""REST API layer for the Classroom Behaviour Detection project.

This package is intentionally *additive*: it never modifies the existing
Streamlit application, database schema or detection modules. It simply exposes
the already-implemented Python logic (``config``, ``database.db``,
``dashboard.analytics`` and the detection status probes) over HTTP so the React
frontend can consume real data with Axios.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
