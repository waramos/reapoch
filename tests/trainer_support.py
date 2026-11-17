def make_trainer(run, **kwargs):
    import torch

    from training_tracker.torch import select_device
    from training_tracker.trainer import Trainer

    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    return Trainer(
        run,
        model,
        lambda p: torch.optim.SGD(p, lr=1.0),
        lambda model, batch, ctx: model(batch).mean(),
        backend=select_device(run, backend="cpu", probe=False),
        **kwargs,
    )
