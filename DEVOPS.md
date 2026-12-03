

\# CardioAI - DevOps Implementation



\## 1. Project Overview

CardioAI is a heart disease prediction web application developed using Python Flask and Machine Learning.



DevOps practices are integrated to manage source code, containerize the application, automate testing, and build the application through CI.



\## 2. Tools and Technologies

\- Git: Version control

\- GitHub: Remote source code repository

\- Docker: Application containerization

\- Docker Compose: Container management

\- GitHub Actions: CI automation

\- Python 3.12: Application and testing environment

\- Pytest: Automated testing framework



\## 3. Git and GitHub

\- Created a Git repository for CardioAI.

\- Used the main branch for source code management.

\- Added a .gitignore file to exclude virtual environments, local datasets, and database files.

\- Committed and pushed project changes to GitHub.



Repository:

https://github.com/siddharthbabbur-ux/CardioAI-DevOps



\## 4. Docker Implementation

Created a Dockerfile using Python 3.12-slim.



The Docker image:

\- Installs project dependencies.

\- Copies application files and trained models.

\- Runs the Flask application using Gunicorn.

\- Exposes port 5000.

\- Uses a non-root application user.



Docker Compose manages the application container, persistent storage, port mapping, and health checks.



Run the application:



&#x20;   docker compose up -d --build



Check containers:



&#x20;   docker compose ps



View logs:



&#x20;   docker compose logs



Access the application:



&#x20;   http://localhost:5000



\## 5. CI Pipeline Using GitHub Actions

Created the workflow:



&#x20;   .github/workflows/ci.yml



The workflow runs automatically on:

\- Push to main

\- Pull requests targeting main



Pipeline stages:

1\. Checkout repository.

2\. Set up Python 3.12.

3\. Install dependencies.

4\. Execute automated tests using pytest.

5\. Build the Docker image.



\## 6. Automated Testing

Used pytest to execute the application's automated tests.



Local test command:



&#x20;   python -m pytest -v



Previously verified local test result:

5 tests passed.



GitHub Actions also completed the automated test step successfully.



\## 7. CI Pipeline Verification

The GitHub Actions workflow completed successfully.



Verified stages:

\- Repository checkout: Successful

\- Python setup: Successful

\- Dependency installation: Successful

\- Automated tests: Successful

\- Docker image build: Successful



\## 8. Conclusion

DevOps practices have been integrated into CardioAI using Git, GitHub, Docker, Docker Compose, and GitHub Actions.



The project now supports source code version control, application containerization, automated testing, and continuous integration.



