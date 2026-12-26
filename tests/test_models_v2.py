
from pathlib import Path

import sys
import io

import torch
import torch.nn as nn

from torch.utils.data import DataLoader


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from models import (
    build_model,
    count_parameters
)

from features_v2 import (
    FEATURE_CONFIGS,
    SEQUENCE_LENGTH
)

from dataset_v2 import (
    create_grouped_dataloaders_v2
)


MODEL_NAMES = [
    "lstm",
    "bilstm_attention",
    "transformer"
]

NUM_CLASSES = 8

BATCH_SIZE = 4


# =====================================================
# 1. FORWARD PROPAGATION
# =====================================================

def test_forward_pass(device):

    print("\nFORWARD PROPAGATION TESTS")
    print("-" * 60)

    for model_name in MODEL_NAMES:

        for config, input_dim in FEATURE_CONFIGS.items():

            model = build_model(
                model_name,
                num_classes=NUM_CLASSES,
                input_dim=input_dim
            ).to(device)

            model.eval()

            inputs = torch.randn(
                BATCH_SIZE,
                SEQUENCE_LENGTH,
                input_dim,
                device=device
            )

            with torch.inference_mode():

                outputs = model(inputs)

            assert outputs.shape == (
                BATCH_SIZE,
                NUM_CLASSES
            )

            assert torch.isfinite(
                outputs
            ).all()

            print(
                f"[PASS] {model_name:20s} "
                f"{config:6s} "
                f"Output: {tuple(outputs.shape)} "
                f"Params: {count_parameters(model):,}"
            )


# =====================================================
# 2. BACKPROPAGATION
# =====================================================

def test_backward_pass(device):

    print("\nBACKPROPAGATION TESTS")
    print("-" * 60)

    criterion = nn.CrossEntropyLoss()

    for model_name in MODEL_NAMES:

        for config, input_dim in FEATURE_CONFIGS.items():

            model = build_model(
                model_name,
                num_classes=NUM_CLASSES,
                input_dim=input_dim
            ).to(device)

            model.train()

            inputs = torch.randn(
                BATCH_SIZE,
                SEQUENCE_LENGTH,
                input_dim,
                device=device
            )

            labels = torch.randint(
                0,
                NUM_CLASSES,
                (BATCH_SIZE,),
                device=device
            )

            outputs = model(inputs)

            loss = criterion(
                outputs,
                labels
            )

            assert torch.isfinite(loss)

            loss.backward()

            for name, parameter in (
                model.named_parameters()
            ):

                if parameter.requires_grad:

                    assert parameter.grad is not None, (
                        f"Missing gradient: {name}"
                    )

                    assert torch.isfinite(
                        parameter.grad
                    ).all(), (
                        f"Invalid gradient: {name}"
                    )

            print(
                f"[PASS] {model_name:20s} "
                f"{config:6s} "
                f"Loss: {loss.item():.4f}"
            )


# =====================================================
# 3. ATTENTION WEIGHT NORMALIZATION
# =====================================================

def test_attention_weights(device):

    model = build_model(
        "bilstm_attention",
        num_classes=NUM_CLASSES,
        input_dim=521
    ).to(device)

    model.eval()

    inputs = torch.randn(
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        521,
        device=device
    )

    with torch.inference_mode():

        logits, attention_weights = model(
            inputs,
            return_attention=True
        )

    if attention_weights.ndim == 3:

        attention_weights = (
            attention_weights.squeeze(-1)
        )

    assert logits.shape == (
        BATCH_SIZE,
        NUM_CLASSES
    )

    assert attention_weights.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH
    )

    assert torch.all(
        attention_weights >= 0
    )

    attention_sums = (
        attention_weights.sum(dim=1)
    )

    torch.testing.assert_close(

        attention_sums,

        torch.ones(
            BATCH_SIZE,
            device=device
        ),

        atol=1e-5,

        rtol=1e-5

    )

    print(
        "[PASS] Attention weights "
        "sum to one"
    )


# =====================================================
# 4. BACKWARD COMPATIBILITY
# =====================================================

def test_backward_compatibility():

    for model_name in MODEL_NAMES:

        default_model = build_model(
            model_name,
            num_classes=NUM_CLASSES
        )

        explicit_model = build_model(
            model_name,
            num_classes=NUM_CLASSES,
            input_dim=327
        )

        default_shapes = {

            name: tuple(value.shape)

            for name, value in (
                default_model.state_dict().items()
            )

        }

        explicit_shapes = {

            name: tuple(value.shape)

            for name, value in (
                explicit_model.state_dict().items()
            )

        }

        assert (
            default_shapes == explicit_shapes
        )

        assert (

            count_parameters(default_model)

            == count_parameters(explicit_model)

        )

        print(
            f"[PASS] V1 compatibility: "
            f"{model_name}"
        )


# =====================================================
# 5. CHECKPOINT ROUND-TRIP
# =====================================================

def test_checkpoint_roundtrip(device):

    for config, input_dim in FEATURE_CONFIGS.items():

        model = build_model(
            "bilstm_attention",
            num_classes=NUM_CLASSES,
            input_dim=input_dim
        ).to(device)

        model.eval()

        inputs = torch.randn(
            BATCH_SIZE,
            SEQUENCE_LENGTH,
            input_dim,
            device=device
        )

        with torch.inference_mode():

            original_outputs = model(
                inputs
            )

        checkpoint = {

            "model_name": "bilstm_attention",

            "model_state_dict": model.state_dict(),

            "num_classes": NUM_CLASSES,

            "feature_dim": input_dim,

            "feature_config": config,

            "sequence_length": SEQUENCE_LENGTH

        }

        buffer = io.BytesIO()

        torch.save(
            checkpoint,
            buffer
        )

        buffer.seek(0)

        loaded = torch.load(

            buffer,

            map_location=device,

            weights_only=True

        )

        restored_model = build_model(

            loaded["model_name"],

            num_classes=loaded["num_classes"],

            input_dim=loaded["feature_dim"]

        ).to(device)

        restored_model.load_state_dict(
            loaded["model_state_dict"]
        )

        restored_model.eval()

        with torch.inference_mode():

            restored_outputs = restored_model(
                inputs
            )

        torch.testing.assert_close(

            original_outputs,

            restored_outputs,

            atol=1e-6,

            rtol=1e-5

        )

        print(
            f"[PASS] Checkpoint round-trip: "
            f"{config}"
        )


# =====================================================
# 6. REAL DATA TRAINING STEP
# =====================================================

def test_real_training_step(device):

    train_loader, val_loader = (
        create_grouped_dataloaders_v2(

            fold=1,

            batch_size=16,

            feature_config="v2_c",

            augmentation_profile="full",

            num_workers=0,

            seed=42

        )
    )

    model = build_model(

        "bilstm_attention",

        num_classes=NUM_CLASSES,

        input_dim=521

    ).to(device)

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=0.001,

        weight_decay=1e-4

    )

    criterion = nn.CrossEntropyLoss()

    features, labels = next(
        iter(train_loader)
    )

    features = features.to(device)

    labels = labels.to(device)

    model.train()

    optimizer.zero_grad()

    outputs = model(features)

    loss = criterion(
        outputs,
        labels
    )

    assert torch.isfinite(loss)

    loss.backward()

    gradient_norm = (
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )
    )

    assert torch.isfinite(
        gradient_norm
    )

    optimizer.step()

    for parameter in model.parameters():

        assert torch.isfinite(
            parameter
        ).all()

    print(
        "[PASS] Real augmented training batch"
    )

    print(
        "       Input shape:",
        tuple(features.shape)
    )

    print(
        "       Output shape:",
        tuple(outputs.shape)
    )

    print(
        "       Training loss:",
        round(loss.item(), 4)
    )

    print(
        "       Gradient norm:",
        round(gradient_norm.item(), 4)
    )

    model.eval()

    val_features, val_labels = next(
        iter(val_loader)
    )

    val_features = val_features.to(device)

    val_labels = val_labels.to(device)

    with torch.inference_mode():

        val_outputs = model(
            val_features
        )

        val_loss = criterion(
            val_outputs,
            val_labels
        )

    assert torch.isfinite(
        val_loss
    )

    print(
        "[PASS] Real validation batch"
    )

    print(
        "       Validation loss:",
        round(val_loss.item(), 4)
    )


# =====================================================
# MAIN
# =====================================================

def main():

    torch.manual_seed(42)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(42)

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"

    )

    print("\nMODEL ARCHITECTURE V2 TESTS")

    print("=" * 60)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    test_forward_pass(device)

    test_backward_pass(device)

    print("\nADDITIONAL MODEL TESTS")
    print("-" * 60)

    test_attention_weights(device)

    test_backward_compatibility()

    test_checkpoint_roundtrip(device)

    test_real_training_step(device)

    print("\n" + "=" * 60)

    print("ALL MODEL V2 TESTS PASSED")


if __name__ == "__main__":

    main()
