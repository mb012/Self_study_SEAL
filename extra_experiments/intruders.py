import torch

EPSILONS = (0.3, 0.5, 0.7)


def qv_modules(model):
    return [(name, module) for name, module in model.named_modules() if name.endswith(("q_proj", "v_proj"))]


def svd(W):
    W = W.float()
    if W.is_cuda:
        try:
            return torch.linalg.svd(W, full_matrices=False, driver="gesvda")
        except torch.linalg.LinAlgError:
            pass  # gesvda sometimes fails to converge, the default is slower but robust
    return torch.linalg.svd(W, full_matrices=False)


@torch.no_grad()
def get_qv_singular_vectors(model):
    return {name: svd(module.weight).U for name, module in qv_modules(model)}


def max_similarity(original_U, U, k):
    return (U[:, :k].T @ original_U).abs().max(dim=1).values


def count_intruders(original_U, model_U, k=10):
    intruder_dimensions = {}
    for name in model_U:
        similarity = max_similarity(original_U[name], model_U[name], k).tolist()
        intruder_dimensions[name] = {
            "max_similarity": similarity,
            "counts": {str(eps): sum(sim < eps for sim in similarity) for eps in EPSILONS},
        }
    return intruder_dimensions


@torch.no_grad()
def scale_intruder_dimensions(reference_U, model, scale, epsilon=0.5, k=10):
    # like the paper, only the strongest intruder of each matrix is scaled, the rest of the matrix stays the same.
    # one svd per matrix, returned so the caller can reuse it, and the scaled directions so they can be skipped later
    model_U, scaled = {}, {}
    for name, module in qv_modules(model):
        U, S, Vh = svd(module.weight)
        intruders = torch.nonzero(max_similarity(reference_U[name], U, k) < epsilon).squeeze(1)
        if len(intruders) > 0:
            i = intruders[0]
            module.weight.add_(((scale - 1) * S[i] * torch.outer(U[:, i], Vh[i])).to(module.weight.dtype))
            scaled[name] = U[:, i:i + 1]
            U = svd(module.weight).U
        model_U[name] = U
    return model_U, scaled


class IntruderTracker:
    # counts intruders against the original model and optionally scales the strongest one of each q/v matrix after a merge
    def __init__(self, model, count, scale=None, against_base=False):
        self.count, self.scale, self.against_base = count, scale, against_base
        self.base_U = get_qv_singular_vectors(model) if count or scale is not None else None
        self.reference_U = dict(self.base_U) if scale is not None else None

    def initial(self):
        if not self.count:
            return None
        intruders = count_intruders(self.base_U, self.base_U)
        # sanity check, the model compared with itself has no intruders
        assert all(count == 0 for matrix in intruders.values() for count in matrix["counts"].values())
        return intruders

    def after_merge(self, model):
        n_scaled, model_U = None, None
        if self.scale is not None:
            model_U, scaled = scale_intruder_dimensions(self.reference_U, model, self.scale)
            n_scaled = len(scaled)
            if self.against_base:
                # each intruder is scaled once, its direction joins the reference so it is skipped later
                for name, u in scaled.items():
                    self.reference_U[name] = torch.cat([self.reference_U[name], u], dim=1)
            else:
                # only the intruders the next passage adds are scaled, so compare with this model
                self.reference_U = model_U
        intruders = None
        if self.count:
            intruders = count_intruders(self.base_U, model_U if model_U is not None else get_qv_singular_vectors(model))
        return n_scaled, intruders
