import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    if type(x) == float or type(x) == int:
        return 1 / (1 + np.exp((-1)*x))
    else:
        ans = []
        for xi in x:
            ans.append(sigmoid(xi))
        return ans