import sys
import uvicorn


def main():
    print("Starting Slate API server on http://127.0.0.1:8000 ...")
    uvicorn.run("src.apis.main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
