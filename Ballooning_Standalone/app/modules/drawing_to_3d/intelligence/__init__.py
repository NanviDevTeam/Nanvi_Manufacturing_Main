"""Standalone compatibility namespace for the optional projection helper.

The source package initializer eagerly imports unrelated LangGraph, GD&T, CAD
knowledge, and quotation modules. Keep this initializer narrow so the exact
copied projection.py can be imported without those host application features.
"""
