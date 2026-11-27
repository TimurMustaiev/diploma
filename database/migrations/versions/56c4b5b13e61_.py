"""empty message

Revision ID: 56c4b5b13e61
Revises: 4c61008898ad
Create Date: 2026-11-27 13:16:09.615191

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '56c4b5b13e61'
down_revision: Union[str, Sequence[str], None] = '4c61008898ad'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint(
        "experiments_classificator_model_id_fkey",
        "experiments",
        type_="foreignkey",
    )
    op.rename_table("classificator_models", "classifier_models")
    op.alter_column(
        "experiments",
        "classificator_model_id",
        new_column_name="classifier_model_id",
        existing_type=sa.Integer(),
        existing_nullable=False,
    )
    op.create_foreign_key(
        "experiments_classifier_model_id_fkey",
        "experiments",
        "classifier_models",
        ["classifier_model_id"],
        ["id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "experiments_classifier_model_id_fkey",
        "experiments",
        type_="foreignkey",
    )
    op.alter_column(
        "experiments",
        "classifier_model_id",
        new_column_name="classificator_model_id",
        existing_type=sa.Integer(),
        existing_nullable=False,
    )
    op.rename_table("classifier_models", "classificator_models")
    op.create_foreign_key(
        "experiments_classificator_model_id_fkey",
        "experiments",
        "classificator_models",
        ["classificator_model_id"],
        ["id"],
    )
