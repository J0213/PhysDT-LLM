"""
PhysDT-LLM model modules.

Heavy dependencies (transformers) are imported lazily so that lightweight
modules (tokenizer, dual_tower, losses) can be used without installing
the full transformers stack.
"""


def PhysDTLLM(*args, **kwargs):
    from .physdt_llm import PhysDTLLM as _cls
    return _cls(*args, **kwargs)


def PhysicsAwareTokenizer(*args, **kwargs):
    from .tokenizer import PhysicsAwareTokenizer as _cls
    return _cls(*args, **kwargs)


def DualTowerEncoder(*args, **kwargs):
    from .dual_tower import DualTowerEncoder as _cls
    return _cls(*args, **kwargs)


def KnowledgeInjectionModule(*args, **kwargs):
    from .knowledge_injection import KnowledgeInjectionModule as _cls
    return _cls(*args, **kwargs)


def LoRAGenerativeBackbone(*args, **kwargs):
    from .backbone import LoRAGenerativeBackbone as _cls
    return _cls(*args, **kwargs)


def PhysDTLoss(*args, **kwargs):
    from .losses import PhysDTLoss as _cls
    return _cls(*args, **kwargs)
