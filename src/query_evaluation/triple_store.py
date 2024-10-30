from typing import Dict, Any, Optional
import os
from dotenv import load_dotenv
import requests
from urllib.parse import quote
from pathlib import Path
from requests.exceptions import RequestException, Timeout
from query_evaluation.dataset import QEDataset
import logging

class TripleStoreException(Exception):
    """Custom exception for TripleStore-related errors."""
    pass

class TripleStore:
    """A class to interact with a GraphDB triple store.
    
    Handles repository management, data loading, and query execution for RDF data.
    
    Attributes:
        endpoint: Default Base URL of local GraphDB instances
        repository_id: GraphDB ID of the repository to use
        dataset: QEDataset instance containing the data to load
    """
    
    MIN_TRIPLES_THRESHOLD = 70  # GraphDB inits with 
    
    def __init__(
        self, 
        repository_id: str = None, 
        dataset: QEDataset = None, 
        endpoint: str = None,
    ):
        # Load environment variables
        load_dotenv()
        
        self.endpoint = endpoint or os.getenv('GRAPHDB_URL', 'http://localhost:7200').rstrip('/')
        self.repository_id = repository_id or os.getenv('GRAPHDB_REPOSITORY_ID')
        if not self.repository_id:
            raise TripleStoreException("Repository ID must be provided either through constructor or GRAPHDB_REPOSITORY_ID env variable")
            
        self.repository_endpoint = f"{self.endpoint}/repositories/{self.repository_id}"
        self.dataset = dataset
        self.headers = {
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded"
        }
        
        # Initialize repository if needed
        self._ensure_repository_exists()
        self._ensure_data_loaded()
    
    def _ensure_repository_exists(self) -> None:
        """Check if repository exists, raise exception if it doesn't."""
        try:
            repos_url = f"{self.endpoint}/repositories"
            response = requests.get(repos_url, headers=self.headers)
            response.raise_for_status()
            repositories = response.json()
            
            repo_exists = any(
                binding['id']['value'] == self.repository_id 
                for binding in repositories['results']['bindings']
            )
            
            if not repo_exists:
                raise TripleStoreException(f"Repository {self.repository_id} does not exist")
            logging.info(f"Repository {self.repository_id} exists")
            
        except (RequestException, Timeout) as e:
            raise TripleStoreException(f"Failed to check repository: {str(e)}")

    def _ensure_data_loaded(self) -> None:
        """Check if dataset is loaded, upload if not."""
        try:
            count_query = "SELECT (COUNT(*) as ?count) WHERE { ?s ?p ?o }"
            result = self.execute_query(count_query)
            count = int(result['results']['bindings'][0]['count']['value'])

            if count <= self.MIN_TRIPLES_THRESHOLD:
                logging.info("Loading dataset into triple store")
                self._load_dataset()
            else:
                logging.info(f"Dataset already loaded with {count} triples")
                
        except Exception as e:
            raise TripleStoreException(f"Failed to check data loading status: {str(e)}")

    def execute_query(self, query: str, timeout: Optional[int] = None) -> Dict[str, Any]:
        """Executes a SPARQL query against the configured endpoint.
        
        Args:
            query: The SPARQL query string to execute
            timeout: Optional custom timeout for this specific query
            
        Returns:
            Dict containing the JSON response
            
        Raises:
            TripleStoreException: If query execution fails
        """
        try:
            encoded_query = quote(query)
            response = requests.get(
                f"{self.repository_endpoint}?query={encoded_query}",
                headers=self.headers,
            )
            response.raise_for_status()
            return response.json()
            
        except (RequestException) as e:
            raise TripleStoreException(f"Query execution failed: {str(e)}")

    def _load_dataset(self) -> None:
        """Load the dataset's (train+validation) .nt files into the triple store."""
        files_to_load = [
            self.dataset.train_split_location(),
            self.dataset.validation_split_location(),
        ]
        
        for file_path in files_to_load:
            if Path(file_path).exists():
                self._upload_file(Path(file_path))
            else:
                raise Exception(f"File {file_path} does not exist")
    
    def _upload_file(self, file_path: Path) -> None:
        """Upload a single .nt file to the triple store using the SPARQL/RDF4J API.
        
        Args:
            file_path: Path to the .nt file to upload
        """
        upload_url = f"{self.repository_endpoint}/statements"
        headers = {'Content-Type': "application/n-triples"}
        
        with open(file_path, 'rb') as f:
            response = requests.post(
                upload_url,
                data=f,
                headers=headers
            )
            response.raise_for_status()
            logging.info(f"Uploaded {file_path.name}")