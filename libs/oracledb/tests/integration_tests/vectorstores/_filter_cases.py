# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""The existing OracleVS filter contract, shared by every backend."""

FILTER_TEXTS = ["Strawberry", "Banana", "Blueberry"]

FILTER_METADATA = [
    {
        "id": "1",
        "name": "Jason",
        "age": 45,
        "address": [
            {"street": "25 A street", "city": "Mono Vista", "zip": 94088, "state": "CA"}
        ],
        "drinks": "tea",
    },
    {
        "id": "2",
        "name": "Mary",
        "age": 50,
        "address": [
            {
                "street": "15 C street",
                "city": "Mono Vista",
                "zip": 97090,
                "state": "OR",
            },
            {
                "street": "30 ABC avenue",
                "city": "Markstown",
                "zip": 90001,
                "state": "CA",
            },
        ],
    },
    {"id": "3", "name": "Mark", "age": 65, "drinks": ["soda", "tea"]},
]

# Each case lists the predicate, expected IDs, and whether REST supports it.
FILTER_CASES = [
    ({"drinks": {"$exists": True}}, ["1", "3"], True),
    ({"address.zip": 94088}, ["1"], True),
    ({"name": {"$eq": "Jason"}}, ["1"], True),
    ({"drinks": {"$ne": "tea"}}, ["3"], True),
    ({"drinks": {"$eq": ["soda", "tea"]}}, ["3"], True),
    ({"drinks": {"$ne": ["soda", "tea"]}}, ["1"], False),
    (
        {
            "address[0]": {
                "$eq": {
                    "street": "25 A street",
                    "city": "Mono Vista",
                    "zip": 94088,
                    "state": "CA",
                }
            }
        },
        ["1"],
        False,
    ),
    (
        {
            "address[0]": {
                "$ne": {
                    "street": "25 A street",
                    "city": "Mono Vista",
                    "zip": 94088,
                    "state": "CA",
                }
            }
        },
        ["2"],
        False,
    ),
    (
        {"$or": [{"drinks": {"$exists": False}}, {"drinks": {"$ne": "tea"}}]},
        ["2", "3"],
        True,
    ),
    (
        {"$or": [{"drinks": {"$exists": False}}, {"drinks": {"$ne": ["soda", "tea"]}}]},
        ["1", "2"],
        False,
    ),
    ({"age": {"$gt": 45, "$lt": 55}}, ["2"], True),
    ({"age": {"$gt": 45}}, ["2", "3"], True),
    ({"age": {"$lt": 55}}, ["1", "2"], True),
    ({"age": {"$gte": 65}}, ["3"], True),
    ({"age": {"$lte": 50}}, ["1", "2"], True),
    ({"age": {"$between": [49, 51]}}, ["2"], True),
    ({"name": {"$startsWith": "Mar"}}, ["2", "3"], True),
    ({"name": {"$hasSubstring": "ar"}}, ["2", "3"], True),
    ({"name": {"$instr": "ar"}}, ["2", "3"], True),
    ({"name": {"$regex": ".*ar.*"}}, ["2", "3"], True),
    ({"name": {"$like": "%ar%"}}, ["2", "3"], True),
    ({"name": {"$in": ["Mark", "Mary"]}}, ["2", "3"], True),
    ({"name": {"$nin": ["Mark", "Mary"]}}, ["1"], True),
    ({"drinks": {"$all": ["tea", "soda"]}}, ["3"], True),
    ({"drinks": {"$all": ["tea"]}}, ["1", "3"], True),
    ({"drinks": {"$not": {"$all": ["tea", "soda"]}}}, ["1", "2"], True),
    ({"address[*].zip": {"$in": [94088, 1]}}, ["1"], True),
    ({"address[1].zip": 90001}, ["2"], True),
    ({"drinks[0,1]": "soda"}, ["3"], True),
    ({"drinks[1 to 2]": "soda"}, [], True),
    ({"drinks": "tea"}, ["1", "3"], True),
    ({"drinks[*]": "tea"}, ["1", "3"], True),
    ({"name": "Jason"}, ["1"], True),
    ({"address.zip": {"$not": {"$eq": "90001"}}}, ["1", "3"], True),
    ({"age": {"$not": {"$gt": 46, "$lt": 65}}}, ["1", "3"], True),
    ({"$and": [{"name": {"$startsWith": "Ja"}}, {"drinks": "tea"}]}, ["1"], True),
    ({"name": {"$startsWith": "Ja"}, "drinks": "tea"}, ["1"], True),
    ({"$or": [{"drinks": "soda"}, {"address.zip": {"$lt": 94000}}]}, ["2", "3"], True),
    ({"$nor": [{"drinks": "soda"}, {"address.zip": {"$lt": 94000}}]}, ["1"], True),
    (
        {
            "$and": [
                {"age": {"$gte": 60}},
                {"$or": [{"name": "Jason"}, {"drinks": {"$in": ["tea", "soda"]}}]},
            ]
        },
        ["3"],
        True,
    ),
    (
        {
            "$or": [
                {"$and": [{"name": "Jason"}, {"drinks": {"$in": ["tea", "soda"]}}]},
                {"$nor": [{"age": {"$lt": 65}}, {"name": "Jason"}]},
            ]
        },
        ["1", "3"],
        True,
    ),
    (
        {
            "age": 65,
            "$or": [
                {"$and": [{"name": "Jason"}, {"drinks": {"$in": ["tea", "soda"]}}]},
                {"$nor": [{"age": {"$lt": 65}}, {"name": "Jason"}]},
            ],
        },
        ["3"],
        True,
    ),
    (
        {
            "age": 65,
            "name": {"$regex": "*rk"},
            "$or": [
                {"$and": [{"name": "Jason"}, {"drinks": {"$in": ["tea", "soda"]}}]},
                {"$nor": [{"age": {"$lt": 65}}, {"name": "Jason"}]},
            ],
        },
        ["3"],
        True,
    ),
]
