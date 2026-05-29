# Upload Guide

Use these steps if you want to upload only this `rag-chatbot` project to GitLab, GitHub, Codeberg, or another Git hosting site.

## 1. Create a New Remote Repository

Create an empty repository on your hosting site. Do not add a README there because this project already has one.

## 2. Prepare the Local Repository

From this folder:

```bash
cd /home/chandu/ai-project/rag-chatbot
```

If this folder is not already its own Git repository, initialize it:

```bash
git init
```

Check what will be uploaded:

```bash
git status
```

The files ignored by `.gitignore` should not be committed:

- `.env`
- `venv/`
- `vector_store/`
- files starting with `=`

## 3. Commit the Project

```bash
git add app.py requirements.txt README.md .gitignore .env.example LICENSE UPLOAD_GUIDE.md
git commit -m "Initial commit"
```

## 4. Connect the Remote Repository

Replace the URL with your repository URL:

```bash
git remote add origin <your-repository-url>
git branch -M main
git push -u origin main
```

## 5. Check the Website

After pushing, confirm that the repository page shows:

- `README.md`
- `app.py`
- `requirements.txt`
- `.env.example`
- `.gitignore`
- `LICENSE`

Do not upload `.env`, `venv/`, or `vector_store/`.
