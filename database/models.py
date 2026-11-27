from datetime import datetime, timezone
from sqlalchemy import (
    DateTime,
    JSON,
    String,
    Text,
    ForeignKey,
    Integer
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship
)


class Base(DeclarativeBase):
    pass


class ClassifierModel(Base):
    __tablename__ = "classifier_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)


class Dataset(Base):
    __tablename__ = "datasets"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id"),
        nullable=False,
    )
    classifier_model_id: Mapped[str] = mapped_column(
        ForeignKey("classifier_models.id"),
        nullable=False,
    )
    parameters: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    final_metrics: Mapped[dict[str, object]] = mapped_column(JSON)
    artifact_path: Mapped[str] = mapped_column(Text)
    selected_attributes: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    rules: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    dataset: Mapped["Dataset"] = relationship()
    classifier_model: Mapped["ClassifierModel"] = relationship()