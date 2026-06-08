from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    supabase_url: str = "http://localhost:54321"
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    supabase_jwt_secret: str = ""
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:54322/postgres"
    email_from: str = "Cygnus <notifications@cygnus.app>"
    frontend_url: str = "http://localhost:5173"
    environment: str = "development"
    storage_bucket_attachments: str = "issue-attachments"
    storage_bucket_project_files: str = "project-files"


settings = Settings()
