# Deployment

1. Train the real model locally using PaySim.
2. Replace the bundled demo artifact with the real `models/fraud_pipeline.joblib` and metadata.
3. Commit the artifact only if your hosting/storage plan allows it; for larger artifacts, move the model to object storage and update `MODEL_PATH`.
4. Push the repository to GitHub.
5. Create the PostgreSQL database in Supabase and set `DATABASE_URL` in Render.
6. Deploy the FastAPI service.
7. Deploy the Streamlit service and set `BACKEND_URL` to the public FastAPI URL.

The included Render blueprint uses manual (`sync: false`) environment variables so credentials are not stored in Git.
