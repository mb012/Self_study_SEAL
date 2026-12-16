import torch

EPSILONS = (0.3, 0.5, 0.7)


@torch.no_grad()
def get_qv_singular_vectors(model):
    singular_vectors = {}
    for name, module in model.named_modules():
        if name.endswith(("q_proj", "v_proj")):
            singular_vectors[name] = torch.linalg.svd(module.weight.float(), full_matrices=False).U
    return singular_vectors


def get_intruder_dimensions(original_U, model, k=10):
    model_U = get_qv_singular_vectors(model)
    intruder_dimensions = {}
    for name, module in model.named_modules():
        if name.endswith(("q_proj", "v_proj")):
            top_singular_directions = model_U[name][:, :k]
            cosine_similarity = (top_singular_directions.T @ original_U[name]).abs()
            max_similarity = cosine_similarity.max(dim=1).values.tolist()
            intruder_dimensions[name] = {
                "max_similarity": max_similarity,
                "counts": {str(eps): sum(sim < eps for sim in max_similarity) for eps in EPSILONS},
            }
    return intruder_dimensions
