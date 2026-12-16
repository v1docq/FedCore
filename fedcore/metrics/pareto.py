"""Pareto dominance: no worse in every objective and better in at least one."""


def nondominated_indices(vectors, *, maximize):
    """Compare already validated finite vectors exactly, preserving ties and input order."""
    # Sign changes keep arbitrarily large integer byte counts exact.
    ordered = [tuple(-value if higher else value for value, higher in zip(row, maximize))
               for row in vectors]
    return tuple(index for index, row in enumerate(ordered)
                 if not any(other != row and all(a <= b for a, b in zip(other, row))
                            for other in ordered))


class ParetoMetrics:
    def pareto_metric_list(self,costs,maximise=True):
        import torch

        values=torch.as_tensor(costs)
        if values.numel()==0:
            return torch.zeros(values.shape[0] if values.ndim else 0,dtype=torch.bool,device=values.device)
        if values.ndim!=2:raise ValueError('Pareto costs must have shape [objects, objectives]')
        if not torch.isfinite(values).all():raise ValueError('Pareto costs must be finite (NaN/Inf unsupported)')
        directions=torch.as_tensor(maximise,dtype=torch.bool,device=values.device)
        if directions.ndim and directions.shape!=(values.shape[1],):raise ValueError('One direction per objective required')
        mask=torch.ones(len(values),dtype=torch.bool,device=values.device)
        for i in range(len(values)):
            no_worse=torch.where(directions,values>=values[i],values<=values[i]).all(-1)
            better=torch.where(directions,values>values[i],values<values[i]).any(-1)
            dominates=no_worse & better
            mask[i]=not bool(dominates.any())
        return mask
