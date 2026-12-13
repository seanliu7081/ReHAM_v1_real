"""One CUDA graph for repeated solver steps on a fixed objective, level and batch."""
import torch


class CudaStep:
    """The caller owns one step per solver invocation. Scene, multipliers, unit
    signature and shape are consequently constant for the lifetime of the graph.
    Tuple arguments are copied into fixed storage before replay. Outputs stay
    readable until the next replay; each solver consumes them in stream order.
    """

    def __init__(self, step, objective):
        self.step = step
        self.objective = objective
        self.stats = objective.graph_stats
        self.graph = None
        self.stream = None
        self.disabled = False

    def count(self, key):
        self.stats[key] = self.stats.get(key, 0) + 1

    def __call__(self, *args):
        if self.disabled:
            return self.step(*args)
        if self.stream is None:
            # Prime lazy handles and objective constants on the capture stream.
            device = args[0].device
            outer = torch.cuda.current_stream(device)
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(outer)
            with torch.cuda.stream(self.stream):
                outputs = self.step(*args)
                for arg in args:
                    arg.record_stream(self.stream)
            outer.wait_stream(self.stream)
            for output in outputs:
                output.record_stream(outer)
            return outputs
        if self.graph is None:
            before = self.objective.evals
            graph = torch.cuda.CUDAGraph()
            self.inputs = tuple(arg.detach().clone() for arg in args)
            current = torch.cuda.current_stream(args[0].device)
            self.stream.wait_stream(current)
            try:
                with torch.cuda.stream(self.stream):
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        self.outputs = self.step(*self.inputs)
                    finally:
                        graph.capture_end()
            except RuntimeError as exc:
                # Unsupported capture operations fall back for this shape only.
                # An unrelated runtime/shape/kernel error must remain visible.
                if not any(word in str(exc).lower() for word in ("captur", "out of memory", "not supported")):
                    raise
                self.objective.evals = before
                self.count("graph_fallbacks")
                self.disabled = True
                return self.step(*args)
            self.rows = self.objective.evals - before
            self.objective.evals = before
            self.graph = graph
            self.count("graph_captures")
        else:
            for dst, src in zip(self.inputs, args):
                dst.copy_(src)
        self.graph.replay()
        self.objective.evals += self.rows
        self.count("graph_replays")
        return self.outputs
