"""Downstream rxgraph extension exposing the native `hop_budget` kernel."""

from . import _native
from rxgraph.plugin import export_api
from ._native import find_implicit_path as find_implicit_path

export_api(globals(), _native)
