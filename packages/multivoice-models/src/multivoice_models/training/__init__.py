"""Resumable training recipes for multivoice-flow.

Torch-dependent modules (``trainer``, ``data``, ``checkpoint``) require
the ``train`` extra and are imported only when used; ``config`` and
``vocab`` stay torch-free. The CLI is ``python -m multivoice_models.training``.
"""
