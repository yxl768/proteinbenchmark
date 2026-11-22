"""CLI entrypoint for conformation_grounding.paper_run; forwards arguments unchanged."""
import runpy

if __name__ == "__main__":
    runpy.run_module("conformation_grounding.paper_run", run_name="__main__")
