def compute_metrics(y_pred, y_true, threshold=0.5, eps=1e-8):
    """
    Computes segmentation metrics between predicted logits and GT mask.
    Works for tensors on GPU or CPU.
    Returns a dict of scalar floats.
    """
    # Apply sigmoid to logits if not already probabilities
    if y_pred.min() < 0 or y_pred.max() > 1:
        y_pred = torch.sigmoid(y_pred)

    # Binarize
    y_pred = (y_pred > threshold).float()

    # Flatten
    y_true = y_true.view(-1)
    y_pred = y_pred.view(-1)

    # Confusion matrix components
    TP = torch.sum(y_pred * y_true)
    FP = torch.sum(y_pred * (1 - y_true))
    FN = torch.sum((1 - y_pred) * y_true)
    TN = torch.sum((1 - y_pred) * (1 - y_true))

    # Convert to float for divisions
    TP, FP, FN, TN = [x.float() for x in (TP, FP, FN, TN)]

    # Metrics
    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)
    f1_score = 2 * precision * recall / (precision + recall + eps)
    iou = TP / (TP + FP + FN + eps)
    dice = (2 * TP) / (2 * TP + FP + FN + eps)

    return {
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1_score': f1_score.item(),
        'iou': iou.item(),
        'dice': dice.item()
    }
