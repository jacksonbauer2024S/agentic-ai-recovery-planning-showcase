"""Agents of the disruption war room. Built so far: the modeler, the skeptic and the interpreter.

Interfaces the orchestrator will use:
    from agents import Modeler
    m = Modeler()                                   # LLM from .env (VT ARC); or Modeler(llm=FakeLLM([...]))
    p = m.parse(report, "datasets/small")           # -> ParseResult: questions, or a template to confirm
    r = m.draft(p.template, "datasets/small")       # -> ModelerResult: draft folder + check report + diff
    r.skeptic_packet()                              # exactly what the skeptic may read
    r2 = m.revise(r, objections)                    # next round after a rejection
"""
from .interpreter import Interpreter, save_interpretation
from .modeler import Modeler, save_result
from .schemas import DisruptionTemplate, InterpretationResult, ModelerResult, ParseResult

__all__ = ["Interpreter", "save_interpretation", "Modeler", "save_result", "DisruptionTemplate",
           "InterpretationResult", "ModelerResult", "ParseResult"]
