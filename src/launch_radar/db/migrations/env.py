"""Run by Alembic. The open connection comes from `launch_radar.db.alembic_config()`."""

from alembic import context

from launch_radar.db.models import Base

context.configure(
    connection=context.config.attributes["connection"], target_metadata=Base.metadata
)
with context.begin_transaction():
    context.run_migrations()
