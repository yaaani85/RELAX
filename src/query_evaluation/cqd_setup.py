import os
import sys
import torch
from torch.utils.data import DataLoader
import pickle
from collections import defaultdict
from typing import Dict, Set, Tuple, List
from query_evaluation.dataset import QEDataset

query_name_dict = {('e', ('r',)): '1p',
                   ('e', ('r', 'r')): '2p',
                   ('e', ('r', 'r', 'r')): '3p',
                   ('e', ('r', 'r', 'r', 'r')): '4p',
                   (('e', ('r',)), ('e', ('r',))): '2i',
                   (('e', ('r',)), ('e', ('r',)), ('e', ('r',))): '3i',
                   (('e', ('r',)), ('e', ('r',)), ('e', ('r',)), ('e', ('r',))): '4i',
                   ((('e', ('r',)), ('e', ('r',))), ('r',)): 'ip',
                   (('e', ('r', 'r')), ('e', ('r',))): 'pi',
                   (('e', ('r',)), ('e', ('r', 'n'))): '2in',
                   (('e', ('r',)), ('e', ('r',)), ('e', ('r', 'n'))): '3in',
                   ((('e', ('r',)), ('e', ('r', 'n'))), ('r',)): 'inp',
                   (('e', ('r', 'r')), ('e', ('r', 'n'))): 'pin',
                   (('e', ('r', 'r', 'n')), ('e', ('r',))): 'pni',
                   (('e', ('r',)), ('e', ('r',)), ('u',)): '2u-DNF',
                   ((('e', ('r',)), ('e', ('r',)), ('u',)), ('r',)): 'up-DNF',
                   ((('e', ('r', 'n')), ('e', ('r', 'n'))), ('n',)): '2u-DM',
                   ((('e', ('r', 'n')), ('e', ('r', 'n'))), ('n', 'r')): 'up-DM'
                   }
class CQDWrapper:
    """Wrapper for CQD model and data handling"""
    def __init__(self, dataset: QEDataset):
        # Setup paths and imports
        self.cqd_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'cqd_hybrid')
        if self.cqd_path not in sys.path:
            sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # Add src/ to path
            
        # Direct imports from cqd package
        from cqd_hybrid.cqd.base import CQD
        from cqd_hybrid.dataloader import TestDataset
        from cqd_hybrid.util import flatten_query
        
        self.query_name_dict = query_name_dict
        name_query_dict = {value: key for key, value in query_name_dict.items()}
        self.TestDataset = TestDataset
        self.flatten_query = flatten_query
        self.CQD = CQD
        
        self.query_type_converter = {
            "2hop": "2p", "3hop": "3p", "2i": "2i", "3i": "3i", 
            "1hop-2i": "pi", "2i-1hop": "ip", "2u": "2u", "up": "up"
        }
        self.query_type_k = {
            "2hop": 32, "3hop": 2, "2i": 2, "3i": 2,
            "1hop-2i": 256, "2i-1hop": 256, "2u": 512, "up": 512
        }
        
        # Load test data
        print(dataset.query_type)
        self.query_structure = name_query_dict[self.query_type_converter[dataset.query_type]]
        self.test_queries = self._load_test_data(dataset)
        
        # Convert test queries from sets to lists for indexing
        for structure in self.test_queries:
            if isinstance(self.test_queries[structure], set):
                self.test_queries[structure] = list(self.test_queries[structure])
        
        # Create dataloader
        test_queries_flat = flatten_query(self.test_queries)
        self.test_dataloader = DataLoader(
            TestDataset(
                test_queries_flat,
                dataset.num_entities,
                dataset.num_relations,
            ),
            batch_size=1,
            num_workers=0,
            collate_fn=TestDataset.collate_fn
        )
        
        # Initialize model
        self.model = self._init_model(dataset)
        
    def _load_test_data(self, dataset: QEDataset) -> Dict:
        """Load test queries for specific query type"""
        with open(os.path.join(self.cqd_path, "data", dataset.name, "test-queries.pkl"), 'rb') as f:
            test_queries = pickle.load(f)
            
        # Filter for specific query structure
        return {
            self.query_structure: test_queries[self.query_structure]
        }
        
    def _init_model(self, dataset: QEDataset):
        """Initialize and load CQD model"""
     
        model = self.CQD(
            dataset.num_entities,
            dataset.num_relations,
            rank=1000,
            test_batch_size=1,
            reg_weight=0,
            query_name_dict=query_name_dict,
            method='discrete',
            t_norm_name="prod",
            negation_name="standard",
            k=self.query_type_k[dataset.query_type],
            do_sigmoid=False,
            do_normalize=False,
            use_cuda=torch.cuda.is_available(),
            filters={},
            max_norm=1.0,
            max_k=512
        )
        # Load weights
        model_path = os.path.join(self.cqd_path, "models", dataset.name, "checkpoint")
        checkpoint = torch.load(model_path, 
                              map_location='cpu' if not torch.cuda.is_available() else None)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print("model loaded") 
        if torch.cuda.is_available():
            model = model.cuda()
            
        return model
        
    def get_scores_for_id(self, query_id: str, intermediate_targets: List[int] = None) -> torch.Tensor:
        """Get scores for a specific query ID with optional intermediate targets"""
        print(self.query_structure)
        query = self.test_queries[self.query_structure][query_id]
        print(f"Original query: {query}")  # Debug print
        
        # Prepare batch dictionaries
        batch_queries_dict = defaultdict(list)
        batch_idxs_dict = defaultdict(list)
        
        # Handle different query structures
        if isinstance(query[0], tuple):
            query_list = []
            if isinstance(query[0][0], tuple):  # This is an ip query (2i-1hop)
                # First handle the two intersection parts
                for part in query[0]:
                    query_list.append(part[0])  # Add entity
                    query_list.append(part[1][0])  # Add relation
                # Then add the final relation
                query_list.append(query[1][0])  # Add final relation
            elif len(query[0][1]) > 1:  # This is a pi query (1hop-2i)
                # First part: entity and two relations
                query_list.append(query[0][0])  # First entity
                query_list.extend(query[0][1])  # Two relations
                # Second part: entity and one relation
                query_list.append(query[1][0])  # Second entity
                query_list.append(query[1][1][0])  # One relation
            else:  # Regular intersection queries (2i, 3i)
                for part in query:
                    query_list.append(part[0])  # Add entity
                    query_list.append(part[1][0])  # Add relation
        else:
            # Original handling for path queries
            query_list = [query[0]]  # Add entity
            query_list.extend(query[1])  # Add relations
        
        print(f"Flattened query: {query_list}")  # Debug print
        
        # Add query to batch
        batch_queries_dict[self.query_structure].append(query_list)
        batch_idxs_dict[self.query_structure].append(0)
        
        # Convert to tensors
        for query_structure in batch_queries_dict:
            if torch.cuda.is_available():
                batch_queries_dict[query_structure] = torch.LongTensor(batch_queries_dict[query_structure]).cuda()
            else:
                batch_queries_dict[query_structure] = torch.LongTensor(batch_queries_dict[query_structure])
        
        # Create negative sample tensor for all entities
        negative_sample = torch.arange(0, self.model.nentity).unsqueeze(0)
        if torch.cuda.is_available():
            negative_sample = negative_sample.cuda()
            
        # Pass intermediate targets to model
        with torch.no_grad():
            _, negative_logit, _, _ = self.model(
                None,  # positive_sample
                negative_sample,
                None,  # subsampling_weight
                batch_queries_dict,
                batch_idxs_dict,
                intermediate_targets=intermediate_targets  # Add this parameter
            )
            return negative_logit.squeeze(0).cpu()
        

# Import CQD modules

